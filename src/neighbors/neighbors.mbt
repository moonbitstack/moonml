///|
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
fn build_index(
  x : @spec.Matrix,
  backend : IndexBackend,
  metric : @index.Metric,
) -> BuiltIndex {
  let rows : Array[Array[Double]] = []
  for i = 0; i < x.rows; i = i + 1 {
    rows.push(x.row(i))
  }
  match backend {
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
pub struct KNeighborsRegressor {
  k : Int32
  backend : IndexBackend
  metric : @index.Metric
  index : BuiltIndex?
  targets : Array[Double]
  in_dim : Int32
}

///|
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
  x : @spec.Matrix,
  y : Array[Double],
) -> KNeighborsRegressor raise @spec.Refused {
  if x.rows != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  let idx = build_index(x, self.backend, self.metric)
  KNeighborsRegressor::{
    k: self.k,
    backend: self.backend,
    metric: self.metric,
    index: Some(idx),
    targets: y.copy(),
    in_dim: x.cols,
  }
}

///|
pub fn KNeighborsRegressor::predict(
  self : KNeighborsRegressor,
  x : @spec.Matrix,
) -> Array[Double] raise @spec.Refused {
  match self.index {
    None => raise @spec.Refused::NotFitted("KNeighborsRegressor is not fitted")
    Some(idx) => {
      if x.cols != self.in_dim {
        raise @spec.Refused::Shape("feature dimension mismatch")
      }
      let out = Array::make(x.rows, 0.0)
      for i = 0; i < x.rows; i = i + 1 {
        let hits = search_index(idx, x.row(i), self.k)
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
pub struct KNeighborsClassifier {
  k : Int32
  backend : IndexBackend
  metric : @index.Metric
  index : BuiltIndex?
  labels : Array[Int32]
  in_dim : Int32
}

///|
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
  x : @spec.Matrix,
  y : Array[Int32],
) -> KNeighborsClassifier raise @spec.Refused {
  if x.rows != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  let idx = build_index(x, self.backend, self.metric)
  KNeighborsClassifier::{
    k: self.k,
    backend: self.backend,
    metric: self.metric,
    index: Some(idx),
    labels: y.copy(),
    in_dim: x.cols,
  }
}

///|
pub fn KNeighborsClassifier::predict(
  self : KNeighborsClassifier,
  x : @spec.Matrix,
) -> Array[Int32] raise @spec.Refused {
  match self.index {
    None => raise @spec.Refused::NotFitted("KNeighborsClassifier is not fitted")
    Some(idx) => {
      if x.cols != self.in_dim {
        raise @spec.Refused::Shape("feature dimension mismatch")
      }
      let out = Array::make(x.rows, 0)
      for i = 0; i < x.rows; i = i + 1 {
        let hits = search_index(idx, x.row(i), self.k)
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
