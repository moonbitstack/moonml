///|
/// Impute `NaN` entries using the mean of their `k` nearest neighbors (`@neighbors.knn_graph`).
pub fn knn_impute(
  x : @moonvec.NDArray,
  k~ : Int32 = 3,
) -> @moonvec.NDArray raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let col_means = Array::make(d, 0.0)
  for j = 0; j < d; j = j + 1 {
    let mut s = 0.0
    let mut c = 0
    for i = 0; i < n; i = i + 1 {
      let v = data[i * d + j]
      if !v.is_nan() {
        s += v
        c = c + 1
      }
    }
    col_means[j] = if c > 0 { s / c.to_double() } else { 0.0 }
  }
  let filled = Array::makei(n * d, fn(idx) {
    if data[idx].is_nan() {
      col_means[idx % d]
    } else {
      data[idx]
    }
  })
  let g = @neighbors.knn_graph(@spec.from_flat_2d(n, d, filled), k~)
  let out = filled.copy()
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      if data[i * d + j].is_nan() {
        let mut s = 0.0
        let mut c = 0
        for nb in g.indices[i] {
          let v = data[nb * d + j]
          if !v.is_nan() {
            s += v
            c = c + 1
          }
        }
        if c > 0 {
          out[i * d + j] = s / c.to_double()
        }
      }
    }
  }
  @spec.from_flat_2d(n, d, out)
}

///|
/// Fold-internal SMOTE oversampling generating synthetic minority-class samples via `@neighbors.knn_graph`.
pub fn smote(
  x : @moonvec.NDArray,
  y : Array[Int32],
  minority_class~ : Int32 = 1,
  n_synthetic~ : Int32 = 5,
  k~ : Int32 = 3,
  seed~ : UInt64 = 42UL,
) -> (@moonvec.NDArray, Array[Int32]) raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let min_rows : Array[Int32] = []
  for i = 0; i < n && i < y.length(); i = i + 1 {
    if y[i] == minority_class {
      min_rows.push(i)
    }
  }
  if min_rows.length() < 2 || n_synthetic <= 0 {
    return (x, y.copy())
  }
  let mx = @spec.subset_rows(x, min_rows)
  let (_, _, mdata) = @spec.to_flat_2d(mx)
  let eff_k = if k >= min_rows.length() { min_rows.length() - 1 } else { k }
  let g = @neighbors.knn_graph(mx, k=eff_k)
  let sb = Bytes::makei(8, fn(i) { ((seed >> (i * 8)) & 0xFFUL).to_byte() })
  let rng = @moonrand.seeded(sb)
  let out_data = data.copy()
  let out_y = y.copy()
  for _s = 0; _s < n_synthetic; _s = _s + 1 {
    let a = @moonrand.randrange(rng, min_rows.length().to_int64()).to_int()
    let nb_idx = @moonrand.randrange(rng, eff_k.to_int64()).to_int()
    let b = g.indices[a][nb_idx]
    let lam = @moonrand.random(rng)
    for j = 0; j < d; j = j + 1 {
      let va = mdata[a * d + j]
      let vb = mdata[b * d + j]
      out_data.push(va + lam * (vb - va))
    }
    out_y.push(minority_class)
  }
  (@spec.from_flat_2d(n + n_synthetic, d, out_data), out_y)
}

///|
/// Imputation strategy for `SimpleImputer`.
#derive(Eq, @debug.Debug)
pub(all) enum ImputeStrategy {
  Mean
  Median
  Constant(Double)
}

///|
/// Stateful column-wise imputer replacing `NaN` values strictly with training statistics.
pub struct SimpleImputer {
  strategy : ImputeStrategy
  fill_values : Array[Double]
  fitted : Bool
}

///|
/// Creates an unfitted `SimpleImputer` with the given strategy (default `Mean`).
pub fn SimpleImputer::new(
  strategy~ : ImputeStrategy = ImputeStrategy::Mean,
) -> SimpleImputer {
  { strategy, fill_values: [], fitted: false, }
}

///|
pub impl @spec.Transformer for SimpleImputer with fn fit(self, x) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let fills = Array::make(d, 0.0)
  for j = 0; j < d; j = j + 1 {
    match self.strategy {
      Constant(c) => fills[j] = c
      Mean => {
        let mut s = 0.0
        let mut cnt = 0
        for i = 0; i < n; i = i + 1 {
          let v = data[i * d + j]
          if !v.is_nan() {
            s += v
            cnt += 1
          }
        }
        fills[j] = if cnt > 0 { s / cnt.to_double() } else { 0.0 }
      }
      Median => {
        let vals : Array[Double] = []
        for i = 0; i < n; i = i + 1 {
          let v = data[i * d + j]
          if !v.is_nan() {
            vals.push(v)
          }
        }
        if !vals.is_empty() {
          vals.sort()
          let m = vals.length()
          fills[j] = if m % 2 == 1 {
            vals[m / 2]
          } else {
            0.5 * (vals[m / 2 - 1] + vals[m / 2])
          }
        }
      }
    }
  }
  { strategy: self.strategy, fill_values: fills, fitted: true, }
}

///|
pub impl @spec.Transformer for SimpleImputer with fn transform(self, x) {
  if !self.fitted {
    raise @spec.Refused::NotFitted("SimpleImputer is not fitted")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  if d != self.fill_values.length() {
    raise @spec.Refused::Shape("SimpleImputer: feature dimension mismatch")
  }
  let out = Array::makei(n * d, fn(idx) {
    let v = data[idx]
    if v.is_nan() {
      self.fill_values[idx % d]
    } else {
      v
    }
  })
  @spec.from_flat_2d(n, d, out)
}

///|
/// Variance-threshold feature selector dropping constant or near-constant columns.
pub struct VarThresh {
  threshold : Double
  kept : Array[Int32]
  fitted : Bool
}

///|
/// Creates a `VarThresh` selector dropping columns with variance `<= threshold`.
pub fn VarThresh::new(threshold~ : Double = 0.0) -> VarThresh {
  { threshold, kept: [], fitted: false, }
}

///|
pub impl @spec.Transformer for VarThresh with fn fit(self, x) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let kept : Array[Int32] = []
  for j = 0; j < d; j = j + 1 {
    let mut m = 0.0
    for i = 0; i < n; i = i + 1 {
      m += data[i * d + j]
    }
    m /= n.to_double()
    let mut v = 0.0
    for i = 0; i < n; i = i + 1 {
      let diff = data[i * d + j] - m
      v += diff * diff
    }
    v /= n.to_double()
    if v > self.threshold {
      kept.push(j)
    }
  }
  if kept.is_empty() {
    raise @spec.Refused::Data("VarThresh: no feature exceeds threshold")
  }
  { threshold: self.threshold, kept, fitted: true, }
}

///|
pub impl @spec.Transformer for VarThresh with fn transform(self, x) {
  if !self.fitted {
    raise @spec.Refused::NotFitted("VarThresh is not fitted")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  let k = self.kept.length()
  let out = Array::make(n * k, 0.0)
  for i = 0; i < n; i = i + 1 {
    for c = 0; c < k; c = c + 1 {
      out[i * k + c] = data[i * d + self.kept[c]]
    }
  }
  @spec.from_flat_2d(n, k, out)
}

///|
/// Binary threshold transformer mapping values `> threshold` to `1.0`, else `0.0`.
pub struct Binarizer {
  threshold : Double
}

///|
/// Creates a `Binarizer` with split cutoff `threshold`.
pub fn Binarizer::new(threshold~ : Double = 0.0) -> Binarizer {
  { threshold, }
}

///|
pub impl @spec.Transformer for Binarizer with fn fit(self, _x) {
  self
}

///|
pub impl @spec.Transformer for Binarizer with fn transform(self, x) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let out = data.map(fn(v) { if v > self.threshold { 1.0 } else { 0.0 } })
  @spec.from_flat_2d(n, d, out)
}
