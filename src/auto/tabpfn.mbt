///|
/// Zero-AD TabPFN-style prior-fitted contextual tabular ensemble adapter.
/// Standardizes context rows and predicts via multi-bandwidth RBF kernel attention
/// over in-context support rows without gradient training or hyperparameter search.
pub struct PriorTabular {
  bandwidths : Array[Double]
  means : Array[Double]
  stds : Array[Double]
  x_ctx : Array[Double]
  y_ctx : Array[Double]
  n_ctx : Int32
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates an unfitted `PriorTabular` contextual regressor/adapter.
pub fn PriorTabular::new(
  bandwidths~ : Array[Double] = [0.25, 0.75, 2.0],
) -> PriorTabular raise @spec.Refused {
  if bandwidths.is_empty() {
    raise @spec.Refused::Param("PriorTabular: bandwidths cannot be empty")
  }
  for bw in bandwidths {
    if bw <= 0.0 {
      raise @spec.Refused::Param("PriorTabular: bandwidths must be > 0")
    }
  }
  {
    bandwidths: bandwidths.copy(),
    means: [],
    stds: [],
    x_ctx: [],
    y_ctx: [],
    n_ctx: 0,
    in_dim: 0,
    fitted: false,
  }
}

///|
fn fit_prior_stats(
  data : Array[Double],
  n : Int32,
  d : Int32,
) -> (Array[Double], Array[Double], Array[Double]) {
  let means = Array::make(d, 0.0)
  let stds = Array::make(d, 1.0)
  for j = 0; j < d; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < n; i = i + 1 {
      s += data[i * d + j]
    }
    let m = s / n.to_double()
    means[j] = m
    let mut ss = 0.0
    for i = 0; i < n; i = i + 1 {
      let diff = data[i * d + j] - m
      ss += diff * diff
    }
    let sd = (ss / n.to_double()).sqrt()
    stds[j] = if sd > 1.0e-12 { sd } else { 1.0 }
  }
  let norm = Array::makei(n * d, fn(idx) {
    let j = idx % d
    (data[idx] - means[j]) / stds[j]
  })
  (means, stds, norm)
}

///|
pub impl @spec.Regressor for PriorTabular with fn fit(self, x, y) {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n != y.length() || n == 0 {
    raise @spec.Refused::Shape("PriorTabular::fit: invalid X/y")
  }
  let (means, stds, x_ctx) = fit_prior_stats(data, n, d)
  {
    bandwidths: self.bandwidths,
    means,
    stds,
    x_ctx,
    y_ctx: y.copy(),
    n_ctx: n,
    in_dim: d,
    fitted: true,
  }
}

///|
pub impl @spec.Regressor for PriorTabular with fn predict(self, x) {
  if !self.fitted {
    raise @spec.Refused::NotFitted("PriorTabular is not fitted")
  }
  let (m, d, qdata) = @spec.to_flat_2d(x)
  if d != self.in_dim {
    raise @spec.Refused::Shape("PriorTabular: feature dimension mismatch")
  }
  let out = Array::make(m, 0.0)
  let nb = self.bandwidths.length().to_double()
  for q = 0; q < m; q = q + 1 {
    let mut pred_sum = 0.0
    for bw in self.bandwidths {
      let gamma = 0.5 / (bw * bw)
      let mut w_sum = 0.0
      let mut y_sum = 0.0
      for i = 0; i < self.n_ctx; i = i + 1 {
        let mut d2 = 0.0
        for j = 0; j < d; j = j + 1 {
          let zq = (qdata[q * d + j] - self.means[j]) / self.stds[j]
          let diff = zq - self.x_ctx[i * d + j]
          d2 += diff * diff
        }
        let w = @math.exp(-gamma * d2)
        w_sum += w
        y_sum += w * self.y_ctx[i]
      }
      pred_sum += if w_sum > 1.0e-18 { y_sum / w_sum } else { 0.0 }
    }
    out[q] = pred_sum / nb
  }
  out
}
