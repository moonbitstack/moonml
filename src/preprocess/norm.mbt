///|
/// Scale each feature by its maximum absolute value (`[-1, 1]` without shifting sparsity).
pub struct MaxAbsScaler {
  max_abs : Array[Double]
}

///|
/// Creates an unfitted max-absolute scaler.
pub fn MaxAbsScaler::new() -> MaxAbsScaler {
  { max_abs: [], }
}

///|
/// Maps scaled rows back using the learned per-column maximum absolute value.
pub fn MaxAbsScaler::inverse_transform(
  self : MaxAbsScaler,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if self.max_abs.length() != d {
    raise @spec.Refused::NotFitted("MaxAbsScaler is not fitted")
  }
  let out = Array::makei(n * d, fn(idx) { data[idx] * self.max_abs[idx % d] })
  @spec.from_flat_2d(n, d, out)
}

///|
pub impl @spec.Transformer for MaxAbsScaler with fn fit(_self, x) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let ma = Array::make(d, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      let v = data[i * d + j].abs()
      if v > ma[j] {
        ma[j] = v
      }
    }
  }
  for j = 0; j < d; j = j + 1 {
    if ma[j] == 0.0 {
      ma[j] = 1.0
    }
  }
  { max_abs: ma, }
}

///|
pub impl @spec.Transformer for MaxAbsScaler with fn transform(self, x) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let out = Array::makei(n * d, fn(idx) { data[idx] / self.max_abs[idx % d] })
  @spec.from_flat_2d(n, d, out)
}

///|
/// Row-wise vector normalizer (`L1`, `L2`, or `Max` norm).
#derive(Eq, @debug.Debug)
pub(all) enum NormKind {
  L1
  L2
  Max
}

///|
/// Scales each sample row independently to unit norm.
pub struct Normalizer {
  kind : NormKind
}

///|
/// Creates a row-wise normalizer with norm `kind` (default `L2`).
pub fn Normalizer::new(kind~ : NormKind = NormKind::L2) -> Normalizer {
  { kind, }
}

///|
pub impl @spec.Transformer for Normalizer with fn fit(self, _x) {
  self
}

///|
pub impl @spec.Transformer for Normalizer with fn transform(self, x) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let out = data.copy()
  for i = 0; i < n; i = i + 1 {
    let base = i * d
    let norm = match self.kind {
      L1 => {
        let mut s = 0.0
        for j = 0; j < d; j = j + 1 {
          s += data[base + j].abs()
        }
        s
      }
      L2 => {
        let mut s = 0.0
        for j = 0; j < d; j = j + 1 {
          let v = data[base + j]
          s += v * v
        }
        s.sqrt()
      }
      Max => {
        let mut m = 0.0
        for j = 0; j < d; j = j + 1 {
          let v = data[base + j].abs()
          if v > m {
            m = v
          }
        }
        m
      }
    }
    if norm > 1.0e-15 {
      for j = 0; j < d; j = j + 1 {
        out[base + j] = data[base + j] / norm
      }
    }
  }
  @spec.from_flat_2d(n, d, out)
}
