///|
fn center_xy(
  x : @moonvec.NDArray,
  y : Array[Double],
) -> (Int32, Int32, Array[Double], Double, Array[Double], Array[Double]) raise @spec.Refused {
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if rows != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  let n = rows.to_double()
  let x_mean = Array::make(cols, 0.0)
  for j = 0; j < cols; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < rows; i = i + 1 {
      s += data[i * cols + j]
    }
    x_mean[j] = s / n
  }
  let mut y_sum = 0.0
  for v in y {
    y_sum += v
  }
  let y_mean = y_sum / n
  let xc = Array::make(rows * cols, 0.0)
  for i = 0; i < rows; i = i + 1 {
    for j = 0; j < cols; j = j + 1 {
      let idx = i * cols + j
      xc[idx] = data[idx] - x_mean[j]
    }
  }
  let yc = y.map(fn(v) { v - y_mean })
  (rows, cols, x_mean, y_mean, xc, yc)
}

///|
fn solve_ridge_raw(
  x : @moonvec.NDArray,
  y : Array[Double],
  alpha : Double,
  sample_weight? : ArrayView[Double],
) -> (Array[Double], Double) raise @spec.Refused {
  let (rows, p, data) = @spec.to_flat_2d(x)
  if rows != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  let mut w_sum = 0.0
  let ws = Array::makei(rows, fn(i) {
    let wi = match sample_weight {
      Some(sw) => if i < sw.length() { sw[i] } else { 1.0 }
      None => 1.0
    }
    w_sum += wi
    wi
  })
  if w_sum <= 1.0e-15 {
    raise @spec.Refused::Param("sample weights sum must be positive")
  }
  let x_mean = Array::make(p, 0.0)
  for j = 0; j < p; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < rows; i = i + 1 {
      s += ws[i] * data[i * p + j]
    }
    x_mean[j] = s / w_sum
  }
  let mut y_sum = 0.0
  for i = 0; i < rows; i = i + 1 {
    y_sum += ws[i] * y[i]
  }
  let y_mean = y_sum / w_sum
  let gram = Array::make(p * p, 0.0)
  let rhs = Array::make(p, 0.0)
  for j = 0; j < p; j = j + 1 {
    let mut r = 0.0
    for i = 0; i < rows; i = i + 1 {
      r += ws[i] * (data[i * p + j] - x_mean[j]) * (y[i] - y_mean)
    }
    rhs[j] = r
    for k = j; k < p; k = k + 1 {
      let mut s = 0.0
      for i = 0; i < rows; i = i + 1 {
        s += ws[i] *
          (data[i * p + j] - x_mean[j]) *
          (data[i * p + k] - x_mean[k])
      }
      if j == k {
        s += alpha
      }
      gram[j * p + k] = s
      gram[k * p + j] = s
    }
  }
  let a_arr = @moonvec.array(gram) catch {
    _ => raise @spec.Refused::Shape("moonvec array error")
  }
  let a_nd = @moonvec.reshape(a_arr, [p, p]) catch {
    _ => raise @spec.Refused::Shape("moonvec reshape error")
  }
  let b_arr = @moonvec.array(rhs) catch {
    _ => raise @spec.Refused::Shape("moonvec array error")
  }
  let b_nd = @moonvec.reshape(b_arr, [p, 1]) catch {
    _ => raise @spec.Refused::Shape("moonvec reshape error")
  }
  let sol = @linalg.solve(a_nd, b_nd) catch {
    _ => raise @spec.Refused::Convergence("linalg solve error")
  }
  let coef = sol.to_doubles() catch {
    _ => raise @spec.Refused::Shape("moonvec to_doubles error")
  }
  let mut intercept = y_mean
  for j = 0; j < p; j = j + 1 {
    intercept -= x_mean[j] * coef[j]
  }
  (coef, intercept)
}

///|
fn linear_predict(
  coef : Array[Double],
  intercept : Double,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != coef.length() {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let out = Array::make(rows, intercept)
  for i = 0; i < rows; i = i + 1 {
    let mut s = intercept
    let base = i * cols
    for j = 0; j < cols; j = j + 1 {
      s += data[base + j] * coef[j]
    }
    out[i] = s
  }
  out
}

///|
fn emit_linear_mbt(
  fn_name : String,
  coef : Array[Double],
  intercept : Double,
) -> String {
  let sb = StringBuilder()
  sb.write_string("  \{intercept}")
  for j = 0; j < coef.length(); j = j + 1 {
    sb.write_string(" + \{coef[j]} * x[\{j}]")
  }
  @spec.to_moonbit_source(fn_name, sb.to_string())
}

///|
fn sigmoid(z : Double) -> Double {
  if z >= 0.0 {
    1.0 / (1.0 + @math.exp(-z))
  } else {
    let e = @math.exp(z)
    e / (1.0 + e)
  }
}

///|
/// Ordinary least squares linear regression with an intercept.
pub struct OLS {
  coef : Array[Double]
  intercept : Double
  fitted : Bool
}

///|
/// Creates an unfitted OLS regressor.
pub fn OLS::new() -> OLS {
  OLS::{ coef: [], intercept: 0.0, fitted: false, }
}

///|
/// Fits OLS regression with optional per-sample weights.
pub fn OLS::fit(
  _self : OLS,
  x : @moonvec.NDArray,
  y : Array[Double],
  sample_weight? : ArrayView[Double],
) -> OLS raise @spec.Refused {
  let (coef, intercept) = solve_ridge_raw(x, y, 1.0e-12, sample_weight?)
  OLS::{ coef, intercept, fitted: true, }
}

///|
/// Predicts continuous targets for rows of `x`.
pub fn OLS::predict(
  self : OLS,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("OLS is not fitted")
  }
  linear_predict(self.coef, self.intercept, x)
}

///|
pub impl @spec.Regressor for OLS with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for OLS with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.AotCompilable for OLS with fn emit_mbt_predict(self, fn_name) {
  if !self.fitted {
    raise @spec.Refused::NotFitted("OLS is not fitted")
  }
  emit_linear_mbt(fn_name, self.coef, self.intercept)
}

///|
/// Ridge regression with an L2 penalty `alpha` and an unpenalised intercept.
pub struct Ridge {
  alpha : Double
  coef : Array[Double]
  intercept : Double
  fitted : Bool
}

///|
/// Creates an unfitted Ridge regressor; `alpha` must be non-negative (default `1.0`).
pub fn Ridge::new(alpha~ : Double = 1.0) -> Ridge raise @spec.Refused {
  if alpha < 0.0 {
    raise @spec.Refused::Param("Ridge alpha must be >= 0")
  }
  Ridge::{ alpha, coef: [], intercept: 0.0, fitted: false, }
}

///|
/// Fits Ridge regression with optional per-sample weights.
pub fn Ridge::fit(
  self : Ridge,
  x : @moonvec.NDArray,
  y : Array[Double],
  sample_weight? : ArrayView[Double],
) -> Ridge raise @spec.Refused {
  let (coef, intercept) = solve_ridge_raw(x, y, self.alpha, sample_weight?)
  Ridge::{ alpha: self.alpha, coef, intercept, fitted: true, }
}

///|
/// Predicts continuous targets for rows of `x`.
pub fn Ridge::predict(
  self : Ridge,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("Ridge is not fitted")
  }
  linear_predict(self.coef, self.intercept, x)
}

///|
pub impl @spec.Regressor for Ridge with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for Ridge with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.AotCompilable for Ridge with fn emit_mbt_predict(self, fn_name) {
  if !self.fitted {
    raise @spec.Refused::NotFitted("Ridge is not fitted")
  }
  emit_linear_mbt(fn_name, self.coef, self.intercept)
}
