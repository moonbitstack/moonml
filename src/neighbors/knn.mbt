///|
/// Nearest-neighbour index used by k-NN estimators.
pub(all) enum IndexBackend {
  Flat
  KdTree
  Hnsw
  IvfPq
}

///|
enum BuiltIndex {
  FlatIdx(@index.Flat)
  KdIdx(@index.KdTree)
  HnswIdx(@index.Hnsw)
  IvfIdx(@index.IvfPq)
}

///|
fn flat_rows(
  x : @moonvec.NDArray,
) -> (Int32, Int32, Array[Array[Double]]) raise @spec.Refused {
  let (n_rows, n_cols, data) = @spec.to_flat_2d(x)
  let rows : Array[Array[Double]] = []
  for i = 0; i < n_rows; i = i + 1 {
    let row : Array[Double] = []
    let base = i * n_cols
    for j = 0; j < n_cols; j = j + 1 {
      row.push(data[base + j])
    }
    rows.push(row)
  }
  (n_rows, n_cols, rows)
}

///|
fn build_index(
  x : @moonvec.NDArray,
  backend : IndexBackend,
  metric : @index.Metric,
) -> (Int32, Int32, BuiltIndex) raise @spec.Refused {
  let (n_rows, n_cols, rows) = flat_rows(x)
  let built = match backend {
    IndexBackend::Flat => {
      let idx = @index.Flat::new(metric~)
      for r in rows {
        ignore(idx.add(r))
      }
      BuiltIndex::FlatIdx(idx)
    }
    IndexBackend::KdTree =>
      BuiltIndex::KdIdx(@index.KdTree::build(rows, metric~))
    IndexBackend::Hnsw => {
      let idx = @index.Hnsw::new(metric~)
      for r in rows {
        ignore(idx.add(r))
      }
      BuiltIndex::HnswIdx(idx)
    }
    IndexBackend::IvfPq =>
      BuiltIndex::IvfIdx(@index.IvfPq::build(rows, nlist=2, metric~))
  }
  (n_rows, n_cols, built)
}

///|
fn search_index(
  idx : BuiltIndex,
  q : Array[Double],
  k : Int32,
) -> Array[(Int32, Double)] {
  match idx {
    BuiltIndex::FlatIdx(f) => f.search(q[:], k)
    BuiltIndex::KdIdx(kd) => kd.search(q[:], k)
    BuiltIndex::HnswIdx(h) => h.search(q[:], k)
    BuiltIndex::IvfIdx(ivf) => ivf.search(q[:], k)
  }
}

///|
/// K-nearest-neighbour regression backed by a `moonvec/index` structure.
pub struct KNeighborsRegressor {
  k : Int32
  backend : IndexBackend
  metric : @index.Metric
  index : BuiltIndex?
  targets : Array[Double]
  in_dim : Int32
}

///|
/// Creates a k-NN regressor with `k` neighbours (default `3`), index `backend` (default `Flat`) and distance `metric` (default `L2`).
pub fn KNeighborsRegressor::new(
  k~ : Int32 = 3,
  backend~ : IndexBackend = IndexBackend::Flat,
  metric~ : @index.Metric = @index.Metric::L2,
) -> KNeighborsRegressor raise @spec.Refused {
  if k <= 0 {
    raise @spec.Refused::Param("k must be > 0")
  }
  KNeighborsRegressor::{
    k,
    backend,
    metric,
    index: None,
    targets: [],
    in_dim: 0,
  }
}

///|
pub fn KNeighborsRegressor::fit(
  self : KNeighborsRegressor,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> KNeighborsRegressor raise @spec.Refused {
  let (n_rows, n_cols, idx) = build_index(x, self.backend, self.metric)
  if n_rows != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  KNeighborsRegressor::{
    k: self.k,
    backend: self.backend,
    metric: self.metric,
    index: Some(idx),
    targets: y.copy(),
    in_dim: n_cols,
  }
}

///|
pub fn KNeighborsRegressor::predict(
  self : KNeighborsRegressor,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  match self.index {
    None => raise @spec.Refused::NotFitted("KNeighborsRegressor is not fitted")
    Some(idx) => {
      let (n_rows, n_cols, rows) = flat_rows(x)
      if n_cols != self.in_dim {
        raise @spec.Refused::Shape("feature dimension mismatch")
      }
      let out = Array::make(n_rows, 0.0)
      for i = 0; i < n_rows; i = i + 1 {
        let hits = search_index(idx, rows[i], self.k)
        let mut s = 0.0
        for h in hits {
          s += self.targets[h.0]
        }
        out[i] = if hits.is_empty() {
          0.0
        } else {
          s / hits.length().to_double()
        }
      }
      out
    }
  }
}

///|
pub impl @spec.Regressor for KNeighborsRegressor with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for KNeighborsRegressor with fn predict(self, x) {
  self.predict(x)
}

///|
/// K-nearest-neighbour classifier using majority vote over the nearest indexed samples.
pub struct KNeighborsClassifier {
  k : Int32
  backend : IndexBackend
  metric : @index.Metric
  index : BuiltIndex?
  labels : Array[Int32]
  in_dim : Int32
}

///|
/// Creates a k-NN classifier with `k` neighbours (default `3`), index `backend` (default `Flat`) and distance `metric` (default `L2`).
pub fn KNeighborsClassifier::new(
  k~ : Int32 = 3,
  backend~ : IndexBackend = IndexBackend::Flat,
  metric~ : @index.Metric = @index.Metric::L2,
) -> KNeighborsClassifier raise @spec.Refused {
  if k <= 0 {
    raise @spec.Refused::Param("k must be > 0")
  }
  KNeighborsClassifier::{
    k,
    backend,
    metric,
    index: None,
    labels: [],
    in_dim: 0,
  }
}

///|
pub fn KNeighborsClassifier::fit(
  self : KNeighborsClassifier,
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> KNeighborsClassifier raise @spec.Refused {
  let (n_rows, n_cols, idx) = build_index(x, self.backend, self.metric)
  if n_rows != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  KNeighborsClassifier::{
    k: self.k,
    backend: self.backend,
    metric: self.metric,
    index: Some(idx),
    labels: y.copy(),
    in_dim: n_cols,
  }
}

///|
pub fn KNeighborsClassifier::predict(
  self : KNeighborsClassifier,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  match self.index {
    None => raise @spec.Refused::NotFitted("KNeighborsClassifier is not fitted")
    Some(idx) => {
      let (n_rows, n_cols, rows) = flat_rows(x)
      if n_cols != self.in_dim {
        raise @spec.Refused::Shape("feature dimension mismatch")
      }
      let out = Array::make(n_rows, 0)
      for i = 0; i < n_rows; i = i + 1 {
        let hits = search_index(idx, rows[i], self.k)
        let counts : Map[Int32, Int32] = Map([])
        for h in hits {
          let lbl = self.labels[h.0]
          counts[lbl] = counts.get(lbl).unwrap_or(0) + 1
        }
        let mut best_lbl = 0
        let mut best_cnt = -1
        for lbl, cnt in counts {
          if cnt > best_cnt {
            best_cnt = cnt
            best_lbl = lbl
          }
        }
        out[i] = best_lbl
      }
      out
    }
  }
}

///|
pub fn KNeighborsClassifier::predict_proba(
  self : KNeighborsClassifier,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  match self.index {
    None => raise @spec.Refused::NotFitted("KNeighborsClassifier is not fitted")
    Some(idx) => {
      let (n_rows, n_cols, rows) = flat_rows(x)
      if n_cols != self.in_dim {
        raise @spec.Refused::Shape("feature dimension mismatch")
      }
      let cls_map : Map[Int32, Bool] = Map([])
      for lbl in self.labels {
        cls_map[lbl] = true
      }
      let classes : Array[Int32] = []
      for c, _ in cls_map {
        classes.push(c)
      }
      classes.sort()
      let nc = classes.length()
      let out = Array::make(n_rows * nc, 0.0)
      for i = 0; i < n_rows; i = i + 1 {
        let hits = search_index(idx, rows[i], self.k)
        let denom = if hits.is_empty() {
          1.0
        } else {
          hits.length().to_double()
        }
        for h in hits {
          let lbl = self.labels[h.0]
          for ci = 0; ci < nc; ci = ci + 1 {
            if classes[ci] == lbl {
              out[i * nc + ci] += 1.0 / denom
            }
          }
        }
      }
      @spec.from_flat_2d(n_rows, nc, out)
    }
  }
}

///|
pub impl @spec.Classifier for KNeighborsClassifier with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Classifier for KNeighborsClassifier with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.Classifier for KNeighborsClassifier with fn predict_proba(
  self,
  x,
) {
  self.predict_proba(x)
}
