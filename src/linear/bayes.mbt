///|
fn invert_spd(
  mat : Array[Array[Double]],
) -> Array[Array[Double]] raise @spec.Refused {
  let p = mat.length()
  let aug = Array::makei(p, fn(i) {
    Array::makei(2 * p, fn(j) {
      if j < p {
        mat[i][j]
      } else if j - p == i {
        1.0
      } else {
        0.0
      }
    })
  })
  for col = 0; col < p; col = col + 1 {
    let mut piv = col
    let mut best = aug[col][col].abs()
    for r = col + 1; r < p; r = r + 1 {
      if aug[r][col].abs() > best {
        best = aug[r][col].abs()
        piv = r
      }
    }
    if best <= 1.0e-15 {
      raise @spec.Convergence("singular covariance matrix")
    }
    if piv != col {
      let tmp = aug[col]
      aug[col] = aug[piv]
      aug[piv] = tmp
    }
    let diag = aug[col][col]
    for j = col; j < 2 * p; j = j + 1 {
      aug[col][j] /= diag
    }
    for r = 0; r < p; r = r + 1 {
      if r == col {
        continue
      }
      let f = aug[r][col]
      if f != 0.0 {
        for j = col; j < 2 * p; j = j + 1 {
          aug[r][j] -= f * aug[col][j]
        }
      }
    }
  }
  Array::makei(p, fn(i) { Array::makei(p, fn(j) { aug[i][p + j] }) })
}

///|
/// Empirical Bayes ridge regression (`BayesRidge`) with iterative evidence maximization
/// of weight precision `alpha` and noise precision `beta`, returning posterior predictive std.
pub struct BayesRidge {
  max_iter : Int32
  tol : Double
  alpha : Double
  beta : Double
  coef : Array[Double]
  intercept : Double
  x_mean : Array[Double]
  sigma : Array[Array[Double]]
  fitted : Bool
}

///|
/// Creates an unfitted `BayesRidge` empirical Bayes regressor.
pub fn BayesRidge::new(
  max_iter~ : Int32 = 100,
  tol~ : Double = 1.0e-4,
) -> BayesRidge raise @spec.Refused {
  if max_iter < 1 || tol <= 0.0 {
    raise @spec.Refused::Param("BayesRidge: invalid max_iter or tol")
  }
  {
    max_iter,
    tol,
    alpha: 1.0,
    beta: 1.0,
    coef: [],
    intercept: 0.0,
    x_mean: [],
    sigma: [],
    fitted: false,
  }
}

///|
pub impl @spec.Regressor for BayesRidge with fn fit(self, x, y) {
  let (n, p, x_mean, y_mean, xc, yc) = center_xy(x, y)
  let xtx = Array::makei(p, fn(a) {
    Array::makei(p, fn(b) {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        s += xc[i * p + a] * xc[i * p + b]
      }
      s
    })
  })
  let xty = Array::makei(p, fn(a) {
    let mut s = 0.0
    for i = 0; i < n; i = i + 1 {
      s += xc[i * p + a] * yc[i]
    }
    s
  })
  let mut y_var = 0.0
  for i = 0; i < n; i = i + 1 {
    y_var += yc[i] * yc[i]
  }
  let mut alpha = 1.0
  let mut beta = n.to_double() / y_var.max(1.0e-6)
  let mut coef = Array::make(p, 0.0)
  let mut sigma = Array::makei(p, fn(a) {
    Array::makei(p, fn(b) { if a == b { 1.0 } else { 0.0 } })
  })
  for _it = 0; _it < self.max_iter; _it = _it + 1 {
    let mat = Array::makei(p, fn(a) {
      Array::makei(p, fn(b) {
        beta * xtx[a][b] + (if a == b { alpha } else { 0.0 })
      })
    })
    sigma = invert_spd(mat)
    let next_coef = Array::make(p, 0.0)
    for a = 0; a < p; a = a + 1 {
      let mut s = 0.0
      for b = 0; b < p; b = b + 1 {
        s += sigma[a][b] * (beta * xty[b])
      }
      next_coef[a] = s
    }
    let mut gamma = 0.0
    let mut w_sq = 0.0
    for a = 0; a < p; a = a + 1 {
      gamma += (1.0 - alpha * sigma[a][a]).max(0.0)
      w_sq += next_coef[a] * next_coef[a]
    }
    let mut rss = 0.0
    for i = 0; i < n; i = i + 1 {
      let mut pred = 0.0
      for j = 0; j < p; j = j + 1 {
        pred += xc[i * p + j] * next_coef[j]
      }
      let d = yc[i] - pred
      rss += d * d
    }
    let next_alpha = (gamma / w_sq.max(1.0e-12)).max(1.0e-8).min(1.0e8)
    let denom = (n.to_double() - gamma).max(1.0e-6)
    let next_beta = (denom / rss.max(1.0e-12)).max(1.0e-8).min(1.0e8)
    let diff = (next_alpha - alpha).abs() + (next_beta - beta).abs()
    alpha = next_alpha
    beta = next_beta
    coef = next_coef
    if diff < self.tol {
      break
    }
  }
  let mut intercept = y_mean
  for j = 0; j < p; j = j + 1 {
    intercept -= x_mean[j] * coef[j]
  }
  {
    max_iter: self.max_iter,
    tol: self.tol,
    alpha,
    beta,
    coef,
    intercept,
    x_mean,
    sigma,
    fitted: true,
  }
}

///|
/// Predict posterior mean and predictive standard deviation `(means, stds)`.
pub fn BayesRidge::predict_with_std(
  self : BayesRidge,
  x : @moonvec.NDArray,
) -> (Array[Double], Array[Double]) raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("BayesRidge is not fitted")
  }
  let (n, p, data) = @spec.to_flat_2d(x)
  let means = linear_predict(self.coef, self.intercept, x)
  let noise_var = 1.0 / self.beta
  let stds = Array::makei(n, fn(i) {
    let mut quad = 0.0
    for a = 0; a < p; a = a + 1 {
      let xa = data[i * p + a] - self.x_mean[a]
      for b = 0; b < p; b = b + 1 {
        let xb = data[i * p + b] - self.x_mean[b]
        quad += xa * self.sigma[a][b] * xb
      }
    }
    (noise_var + quad.max(0.0)).sqrt()
  })
  (means, stds)
}

///|
pub impl @spec.Regressor for BayesRidge with fn predict(self, x) {
  let (means, _) = self.predict_with_std(x)
  means
}

///|
/// Automatic Relevance Determination (`ARD`) sparse empirical Bayes linear regression
/// with per-feature precision hyperparameters `alphas[j]` driving irrelevant weights to zero.
pub struct Ard {
  max_iter : Int32
  tol : Double
  threshold_alpha : Double
  alphas : Array[Double]
  beta : Double
  coef : Array[Double]
  intercept : Double
  x_mean : Array[Double]
  sigma : Array[Array[Double]]
  fitted : Bool
}

///|
/// Creates an unfitted `Ard` regressor pruning features whose precision exceeds `threshold_alpha`.
pub fn Ard::new(
  max_iter~ : Int32 = 100,
  tol~ : Double = 1.0e-4,
  threshold_alpha~ : Double = 1.0e4,
) -> Ard raise @spec.Refused {
  if max_iter < 1 || tol <= 0.0 || threshold_alpha <= 0.0 {
    raise @spec.Refused::Param("Ard: invalid parameters")
  }
  {
    max_iter,
    tol,
    threshold_alpha,
    alphas: [],
    beta: 1.0,
    coef: [],
    intercept: 0.0,
    x_mean: [],
    sigma: [],
    fitted: false,
  }
}

///|
pub impl @spec.Regressor for Ard with fn fit(self, x, y) {
  let (n, p, x_mean, y_mean, xc, yc) = center_xy(x, y)
  let xtx = Array::makei(p, fn(a) {
    Array::makei(p, fn(b) {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        s += xc[i * p + a] * xc[i * p + b]
      }
      s
    })
  })
  let xty = Array::makei(p, fn(a) {
    let mut s = 0.0
    for i = 0; i < n; i = i + 1 {
      s += xc[i * p + a] * yc[i]
    }
    s
  })
  let mut y_var = 0.0
  for i = 0; i < n; i = i + 1 {
    y_var += yc[i] * yc[i]
  }
  let alphas = Array::make(p, 1.0)
  let mut beta = n.to_double() / y_var.max(1.0e-6)
  let mut coef = Array::make(p, 0.0)
  let mut sigma = Array::makei(p, fn(a) {
    Array::makei(p, fn(b) { if a == b { 1.0 } else { 0.0 } })
  })
  for _it = 0; _it < self.max_iter; _it = _it + 1 {
    let mat = Array::makei(p, fn(a) {
      Array::makei(p, fn(b) {
        beta * xtx[a][b] + (if a == b { alphas[a] } else { 0.0 })
      })
    })
    sigma = invert_spd(mat)
    let next_coef = Array::make(p, 0.0)
    for a = 0; a < p; a = a + 1 {
      if alphas[a] >= self.threshold_alpha {
        next_coef[a] = 0.0
        continue
      }
      let mut s = 0.0
      for b = 0; b < p; b = b + 1 {
        s += sigma[a][b] * (beta * xty[b])
      }
      next_coef[a] = s
    }
    let mut gamma_sum = 0.0
    let mut max_diff = 0.0
    for a = 0; a < p; a = a + 1 {
      let g = (1.0 - alphas[a] * sigma[a][a]).max(0.0)
      gamma_sum += g
      let na = (g / (next_coef[a] * next_coef[a]).max(1.0e-12))
        .max(1.0e-8)
        .min(1.0e8)
      let d = (na - alphas[a]).abs()
      if d > max_diff {
        max_diff = d
      }
      alphas[a] = na
    }
    let mut rss = 0.0
    for i = 0; i < n; i = i + 1 {
      let mut pred = 0.0
      for j = 0; j < p; j = j + 1 {
        pred += xc[i * p + j] * next_coef[j]
      }
      let d = yc[i] - pred
      rss += d * d
    }
    let next_beta = ((n.to_double() - gamma_sum).max(1.0e-6) / rss.max(1.0e-12))
      .max(1.0e-8)
      .min(1.0e8)
    beta = next_beta
    coef = next_coef
    if max_diff < self.tol {
      break
    }
  }
  for a = 0; a < p; a = a + 1 {
    if alphas[a] >= self.threshold_alpha {
      coef[a] = 0.0
    }
  }
  let mut intercept = y_mean
  for j = 0; j < p; j = j + 1 {
    intercept -= x_mean[j] * coef[j]
  }
  {
    max_iter: self.max_iter,
    tol: self.tol,
    threshold_alpha: self.threshold_alpha,
    alphas,
    beta,
    coef,
    intercept,
    x_mean,
    sigma,
    fitted: true,
  }
}

///|
/// Predict posterior mean and predictive standard deviation `(means, stds)`.
pub fn Ard::predict_with_std(
  self : Ard,
  x : @moonvec.NDArray,
) -> (Array[Double], Array[Double]) raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("Ard is not fitted")
  }
  let (n, p, data) = @spec.to_flat_2d(x)
  let means = linear_predict(self.coef, self.intercept, x)
  let noise_var = 1.0 / self.beta
  let stds = Array::makei(n, fn(i) {
    let mut quad = 0.0
    for a = 0; a < p; a = a + 1 {
      let xa = data[i * p + a] - self.x_mean[a]
      for b = 0; b < p; b = b + 1 {
        let xb = data[i * p + b] - self.x_mean[b]
        quad += xa * self.sigma[a][b] * xb
      }
    }
    (noise_var + quad.max(0.0)).sqrt()
  })
  (means, stds)
}

///|
pub impl @spec.Regressor for Ard with fn predict(self, x) {
  let (means, _) = self.predict_with_std(x)
  means
}
