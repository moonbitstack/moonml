///|
/// Maps projected PCA rows back into the original feature space.
pub fn PCA::inverse_transform(
  self : PCA,
  z : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("PCA is not fitted")
  }
  let (n_rows, k, data) = @spec.to_flat_2d(z)
  if k != self.n_components {
    raise @spec.Refused::Shape("PCA::inverse_transform: component mismatch")
  }
  let p = self.mean.length()
  let out = Array::make(n_rows * p, 0.0)
  for i = 0; i < n_rows; i = i + 1 {
    for j = 0; j < p; j = j + 1 {
      let mut s = self.mean[j]
      for c = 0; c < k; c = c + 1 {
        s += data[i * k + c] * self.components[c][j]
      }
      out[i * p + j] = s
    }
  }
  @spec.from_flat_2d(n_rows, p, out)
}

///|
/// Non-negative Matrix Factorization (NMF) via Lee-Seung multiplicative updates (`V ≈ W * H`).
pub fn nmf_fit_transform(
  v : @moonvec.NDArray,
  n_components~ : Int32,
  max_iter~ : Int32 = 80,
) -> (@moonvec.NDArray, @moonvec.NDArray) raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(v)
  let r = if n_components < 1 { 1 } else { n_components }
  let w = Array::makei(n * r, fn(i) { 0.5 + (i % 7).to_double() * 0.1 })
  let h = Array::makei(r * d, fn(i) { 0.5 + (i % 5).to_double() * 0.1 })
  let eps = 1.0e-12
  for _it = 0; _it < max_iter; _it = _it + 1 {
    for k = 0; k < r; k = k + 1 {
      for j = 0; j < d; j = j + 1 {
        let mut num = 0.0
        for i = 0; i < n; i = i + 1 {
          num += w[i * r + k] * data[i * d + j]
        }
        let mut den = eps
        for i = 0; i < n; i = i + 1 {
          let mut wh = 0.0
          for q = 0; q < r; q = q + 1 {
            wh += w[i * r + q] * h[q * d + j]
          }
          den += w[i * r + k] * wh
        }
        h[k * d + j] = h[k * d + j] * (num / den)
      }
    }
    for i = 0; i < n; i = i + 1 {
      for k = 0; k < r; k = k + 1 {
        let mut num = 0.0
        for j = 0; j < d; j = j + 1 {
          num += data[i * d + j] * h[k * d + j]
        }
        let mut den = eps
        for j = 0; j < d; j = j + 1 {
          let mut wh = 0.0
          for q = 0; q < r; q = q + 1 {
            wh += w[i * r + q] * h[q * d + j]
          }
          den += wh * h[k * d + j]
        }
        w[i * r + k] = w[i * r + k] * (num / den)
      }
    }
  }
  (@spec.from_flat_2d(n, r, w), @spec.from_flat_2d(r, d, h))
}
