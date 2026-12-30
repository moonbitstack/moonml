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
