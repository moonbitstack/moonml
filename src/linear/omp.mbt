///|
/// Ridge regression with automatic cross-validation alpha selection.
pub struct RidgeCv {
  alphas : Array[Double]
  folds : Int32
  best_alpha : Double
  model : Ridge
  fitted : Bool
}

///|
/// Creates a `RidgeCv` selector evaluating candidate `alphas` over `folds` CV splits.
pub fn RidgeCv::new(
  alphas~ : Array[Double] = [0.01, 0.1, 1.0, 10.0, 100.0],
  folds~ : Int32 = 3,
) -> RidgeCv raise @spec.Refused {
  if alphas.is_empty() || folds < 2 {
    raise @spec.Refused::Param("RidgeCv: invalid alphas or folds")
  }
  {
    alphas: alphas.copy(),
    folds,
    best_alpha: alphas[0],
    model: Ridge::new(alpha=alphas[0]),
    fitted: false,
  }
}

///|
/// Fits `RidgeCv` and selects the penalty with lowest mean validation MSE.
pub fn RidgeCv::fit(
  self : RidgeCv,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> RidgeCv raise @spec.Refused {
  let (n, _) = @spec.shape2d(x)
  let splits = @spec.kfold_split(n, self.folds, seed=42)
  let mut best_a = self.alphas[0]
  let mut best_mse = 1.0e300
  for alpha in self.alphas {
    let mut sum_m = 0.0
    for pair in splits {
      let (tr, va) = pair
      let m = Ridge::new(alpha~).fit(
        @spec.subset_rows(x, tr),
        tr.map(fn(i) { y[i] }),
      )
      let p = m.predict(@spec.subset_rows(x, va))
      sum_m += @spec.mse(va.map(fn(i) { y[i] }), p)
    }
    let avg = sum_m / splits.length().to_double()
    if avg < best_mse {
      best_mse = avg
      best_a = alpha
    }
  }
  let model = Ridge::new(alpha=best_a).fit(x, y)
  {
    alphas: self.alphas,
    folds: self.folds,
    best_alpha: best_a,
    model,
    fitted: true,
  }
}

///|
/// Predicts continuous targets using the cross-validated Ridge model.
pub fn RidgeCv::predict(
  self : RidgeCv,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("RidgeCv is not fitted")
  }
  self.model.predict(x)
}

///|
pub impl @spec.Regressor for RidgeCv with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for RidgeCv with fn predict(self, x) {
  self.predict(x)
}

///|
/// Orthogonal Matching Pursuit (`OMP`) greedy sparse linear regressor.
pub struct Omp {
  n_nonzero : Int32
  coef : Array[Double]
  intercept : Double
  fitted : Bool
}

///|
/// Creates an `Omp` regressor selecting at most `n_nonzero` active features.
pub fn Omp::new(n_nonzero~ : Int32 = 3) -> Omp raise @spec.Refused {
  if n_nonzero < 1 {
    raise @spec.Refused::Param("Omp: n_nonzero must be >= 1")
  }
  { n_nonzero, coef: [], intercept: 0.0, fitted: false, }
}

///|
pub impl @spec.Regressor for Omp with fn fit(self, x, y) {
  let (n, p, x_mean, y_mean, xc, yc) = center_xy(x, y)
  let k_lim = if self.n_nonzero < p { self.n_nonzero } else { p }
  let active : Array[Int32] = []
  let chosen = Array::make(p, false)
  let mut res = yc.copy()
  let mut sub_coef : Array[Double] = []
  for _step = 0; _step < k_lim; _step = _step + 1 {
    let mut best_j = -1
    let mut best_corr = -1.0
    for j = 0; j < p; j = j + 1 {
      if chosen[j] {
        continue
      }
      let mut dot = 0.0
      let mut norm = 0.0
      for i = 0; i < n; i = i + 1 {
        let xij = xc[i * p + j]
        dot += xij * res[i]
        norm += xij * xij
      }
      let score = if norm > 1.0e-15 { dot.abs() / norm.sqrt() } else { 0.0 }
      if score > best_corr {
        best_corr = score
        best_j = j
      }
    }
    if best_j < 0 || best_corr <= 1.0e-12 {
      break
    }
    chosen[best_j] = true
    active.push(best_j)
    let m = active.length()
    let sub_data = Array::make(n * m, 0.0)
    for i = 0; i < n; i = i + 1 {
      for c = 0; c < m; c = c + 1 {
        sub_data[i * m + c] = xc[i * p + active[c]]
      }
    }
    let (wc, _) = solve_ridge_raw(
      @spec.from_flat_2d(n, m, sub_data),
      yc,
      1.0e-10,
    )
    sub_coef = wc
    res = yc.copy()
    for i = 0; i < n; i = i + 1 {
      for c = 0; c < m; c = c + 1 {
        res[i] -= wc[c] * xc[i * p + active[c]]
      }
    }
  }
  let coef = Array::make(p, 0.0)
  for c = 0; c < active.length(); c = c + 1 {
    coef[active[c]] = sub_coef[c]
  }
  let mut intercept = y_mean
  for j = 0; j < p; j = j + 1 {
    intercept -= x_mean[j] * coef[j]
  }
  { n_nonzero: self.n_nonzero, coef, intercept, fitted: true, }
}

///|
pub impl @spec.Regressor for Omp with fn predict(self, x) {
  if !self.fitted {
    raise @spec.Refused::NotFitted("Omp is not fitted")
  }
  linear_predict(self.coef, self.intercept, x)
}

///|
/// Least Angle Regression (`LARS`) equiangular greedy sparse linear model.
pub struct Lars {
  n_nonzero : Int32
  coef : Array[Double]
  intercept : Double
  fitted : Bool
}

///|
/// Creates an unfitted `Lars` regressor selecting up to `n_nonzero` features along the equiangular path.
pub fn Lars::new(n_nonzero~ : Int32 = 5) -> Lars raise @spec.Refused {
  if n_nonzero < 1 {
    raise @spec.Refused::Param("Lars: n_nonzero must be >= 1")
  }
  { n_nonzero, coef: [], intercept: 0.0, fitted: false, }
}

///|
pub impl @spec.Regressor for Lars with fn fit(self, x, y) {
  let (n, p, x_mean, y_mean, xc, yc) = center_xy(x, y)
  let k_lim = if self.n_nonzero < p { self.n_nonzero } else { p }
  let w = Array::make(p, 0.0)
  let res = yc.copy()
  let active : Array[Int32] = []
  let chosen = Array::make(p, false)
  for _step = 0; _step < k_lim; _step = _step + 1 {
    let corrs = Array::make(p, 0.0)
    let mut best_j = -1
    let mut c_max = 0.0
    for j = 0; j < p; j = j + 1 {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        s += xc[i * p + j] * res[i]
      }
      corrs[j] = s
      if !chosen[j] && s.abs() > c_max {
        c_max = s.abs()
        best_j = j
      }
    }
    if best_j < 0 || c_max <= 1.0e-12 {
      break
    }
    chosen[best_j] = true
    active.push(best_j)
    let m = active.length()
    let sub_data = Array::make(n * m, 0.0)
    let signed_target = Array::make(m, 0.0)
    for c = 0; c < m; c = c + 1 {
      let j = active[c]
      let sgn = if corrs[j] >= 0.0 { 1.0 } else { -1.0 }
      signed_target[c] = sgn
      for i = 0; i < n; i = i + 1 {
        sub_data[i * m + c] = xc[i * p + j] * sgn
      }
    }
    // Gram matrix G = X_s^T X_s + eps I
    let g_data = Array::make(m * m, 0.0)
    for a = 0; a < m; a = a + 1 {
      for b = 0; b < m; b = b + 1 {
        let mut s = 0.0
        for i = 0; i < n; i = i + 1 {
          s += sub_data[i * m + a] * sub_data[i * m + b]
        }
        g_data[a * m + b] = if a == b { s + 1.0e-10 } else { s }
      }
    }
    let ones = Array::make(m, 1.0)
    let inv_g1 = @linalg.solve(
      @spec.from_flat_2d(m, m, g_data),
      @moonvec.array(ones) catch {
        _ => raise @spec.Convergence("Lars vector build failed")
      },
    ) catch {
      _ => raise @spec.Convergence("Lars Gram solve failed")
    }
    let ga = inv_g1.to_doubles() catch {
      _ => raise @spec.Convergence("Lars to_doubles failed")
    }
    let mut denom = 0.0
    for c = 0; c < m; c = c + 1 {
      denom += ga[c]
    }
    if denom <= 1.0e-15 {
      break
    }
    let aa = 1.0 / denom.sqrt()
    let dir = Array::make(m, 0.0)
    let u = Array::make(n, 0.0)
    for c = 0; c < m; c = c + 1 {
      dir[c] = aa * ga[c]
      for i = 0; i < n; i = i + 1 {
        u[i] += sub_data[i * m + c] * dir[c]
      }
    }
    let mut gamma = c_max / aa
    if m < k_lim {
      for j = 0; j < p; j = j + 1 {
        if chosen[j] {
          continue
        }
        let mut aj = 0.0
        for i = 0; i < n; i = i + 1 {
          aj += xc[i * p + j] * u[i]
        }
        let d1 = aa - aj
        let d2 = aa + aj
        if d1 > 1.0e-12 {
          let g1 = (c_max - corrs[j]) / d1
          if g1 > 0.0 && g1 < gamma {
            gamma = g1
          }
        }
        if d2 > 1.0e-12 {
          let g2 = (c_max + corrs[j]) / d2
          if g2 > 0.0 && g2 < gamma {
            gamma = g2
          }
        }
      }
    }
    for c = 0; c < m; c = c + 1 {
      w[active[c]] += gamma * dir[c] * signed_target[c]
    }
    for i = 0; i < n; i = i + 1 {
      res[i] -= gamma * u[i]
    }
  }
  let mut intercept = y_mean
  for j = 0; j < p; j = j + 1 {
    intercept -= x_mean[j] * w[j]
  }
  { n_nonzero: self.n_nonzero, coef: w, intercept, fitted: true, }
}

///|
pub impl @spec.Regressor for Lars with fn predict(self, x) {
  if !self.fitted {
    raise @spec.NotFitted("Lars is not fitted")
  }
  linear_predict(self.coef, self.intercept, x)
}

///|
/// Compute the Lasso regularization path `(alpha, coefs, intercept)` across `alphas`.
pub fn lasso_path(
  x : @moonvec.NDArray,
  y : Array[Double],
  alphas : ArrayView[Double],
  max_iter~ : Int32 = 2000,
  tol~ : Double = 1.0e-8,
) -> Array[(Double, Array[Double], Double)] raise @spec.Refused {
  if alphas.is_empty() {
    raise @spec.Refused::Param("lasso_path: alphas must be non-empty")
  }
  let out : Array[(Double, Array[Double], Double)] = []
  for a in alphas {
    if a < 0.0 {
      raise @spec.Refused::Param("lasso_path: alpha must be >= 0")
    }
    let (coef, intercept) = coord_descent_enet(x, y, a, 1.0, max_iter, tol)
    out.push((a, coef, intercept))
  }
  out
}
