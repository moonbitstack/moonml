///|
fn soft_threshold(z : Double, gamma : Double) -> Double {
  if z > gamma {
    z - gamma
  } else if z < -gamma {
    z + gamma
  } else {
    0.0
  }
}

///|
fn coord_descent_enet(
  x : @moonvec.NDArray,
  y : Array[Double],
  alpha : Double,
  l1_ratio : Double,
  max_iter : Int32,
  tol : Double,
) -> (Array[Double], Double) raise @spec.Refused {
  let (n, p, x_mean, y_mean, xc, yc) = center_xy(x, y)
  let nf = n.to_double()
  let l1 = alpha * l1_ratio * nf
  let l2 = alpha * (1.0 - l1_ratio) * nf
  let col_sq = Array::make(p, 0.0)
  for j = 0; j < p; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < n; i = i + 1 {
      let v = xc[i * p + j]
      s += v * v
    }
    col_sq[j] = s
  }
  let w = Array::make(p, 0.0)
  let r = yc.copy()
  for _iter = 0; _iter < max_iter; _iter = _iter + 1 {
    let mut max_delta = 0.0
    for j = 0; j < p; j = j + 1 {
      let denom = col_sq[j] + l2
      if denom <= 1.0e-15 {
        continue
      }
      let w_old = w[j]
      let mut rho = 0.0
      for i = 0; i < n; i = i + 1 {
        let xij = xc[i * p + j]
        rho += xij * (r[i] + w_old * xij)
      }
      let w_new = soft_threshold(rho, l1) / denom
      let dw = w_new - w_old
      if dw != 0.0 {
        for i = 0; i < n; i = i + 1 {
          r[i] -= dw * xc[i * p + j]
        }
        w[j] = w_new
        let adw = dw.abs()
        if adw > max_delta {
          max_delta = adw
        }
      }
    }
    if max_delta < tol {
      break
    }
  }
  let mut intercept = y_mean
  for j = 0; j < p; j = j + 1 {
    intercept -= x_mean[j] * w[j]
  }
  (w, intercept)
}

///|
/// Lasso regression with an L1 penalty `alpha`, fitted by coordinate descent.
pub struct Lasso {
  alpha : Double
  max_iter : Int32
  tol : Double
  coef : Array[Double]
  intercept : Double
  fitted : Bool
}

///|
/// Creates an unfitted Lasso regressor with `alpha` (default `1.0`), `max_iter` (default `5000`) and `tol` (default `1e-10`).
pub fn Lasso::new(
  alpha~ : Double = 1.0,
  max_iter~ : Int32 = 5000,
  tol~ : Double = 1.0e-10,
) -> Lasso raise @spec.Refused {
  if alpha < 0.0 {
    raise @spec.Refused::Param("Lasso alpha must be >= 0")
  }
  Lasso::{ alpha, max_iter, tol, coef: [], intercept: 0.0, fitted: false, }
}

///|
pub fn Lasso::fit(
  self : Lasso,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> Lasso raise @spec.Refused {
  let (coef, intercept) = coord_descent_enet(
    x,
    y,
    self.alpha,
    1.0,
    self.max_iter,
    self.tol,
  )
  Lasso::{
    alpha: self.alpha,
    max_iter: self.max_iter,
    tol: self.tol,
    coef,
    intercept,
    fitted: true,
  }
}

///|
pub fn Lasso::predict(
  self : Lasso,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("Lasso is not fitted")
  }
  linear_predict(self.coef, self.intercept, x)
}

///|
pub impl @spec.Regressor for Lasso with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for Lasso with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.AotCompilable for Lasso with fn emit_mbt_predict(self, fn_name) {
  if !self.fitted {
    raise @spec.Refused::NotFitted("Lasso is not fitted")
  }
  emit_linear_mbt(fn_name, self.coef, self.intercept)
}

///|
/// Elastic-net regression combining L1 and L2 penalties.
pub struct ElasticNet {
  alpha : Double
  l1_ratio : Double
  max_iter : Int32
  tol : Double
  coef : Array[Double]
  intercept : Double
  fitted : Bool
}

///|
/// Creates an unfitted elastic-net regressor; `l1_ratio` in `[0, 1]` blends L1 and L2 (default `0.5`).
pub fn ElasticNet::new(
  alpha~ : Double = 1.0,
  l1_ratio~ : Double = 0.5,
  max_iter~ : Int32 = 5000,
  tol~ : Double = 1.0e-10,
) -> ElasticNet raise @spec.Refused {
  if alpha < 0.0 || l1_ratio < 0.0 || l1_ratio > 1.0 {
    raise @spec.Refused::Param("invalid ElasticNet parameters")
  }
  ElasticNet::{
    alpha,
    l1_ratio,
    max_iter,
    tol,
    coef: [],
    intercept: 0.0,
    fitted: false,
  }
}

///|
pub fn ElasticNet::fit(
  self : ElasticNet,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> ElasticNet raise @spec.Refused {
  let (coef, intercept) = coord_descent_enet(
    x,
    y,
    self.alpha,
    self.l1_ratio,
    self.max_iter,
    self.tol,
  )
  ElasticNet::{
    alpha: self.alpha,
    l1_ratio: self.l1_ratio,
    max_iter: self.max_iter,
    tol: self.tol,
    coef,
    intercept,
    fitted: true,
  }
}

///|
pub fn ElasticNet::predict(
  self : ElasticNet,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("ElasticNet is not fitted")
  }
  linear_predict(self.coef, self.intercept, x)
}

///|
pub impl @spec.Regressor for ElasticNet with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for ElasticNet with fn predict(self, x) {
  self.predict(x)
}

///|
