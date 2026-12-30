///|
/// Binary logistic regression trained by Newton-Raphson with L2 regularisation strength `1 / c`.
pub struct LogisticRegression {
  c : Double
  max_iter : Int32
  tol : Double
  coef : Array[Double]
  intercept : Double
  fitted : Bool
}

///|
/// Creates an unfitted logistic classifier; `c` must be positive (default `1.0`).
pub fn LogisticRegression::new(
  c~ : Double = 1.0,
  max_iter~ : Int32 = 200,
  tol~ : Double = 1.0e-8,
) -> LogisticRegression raise @spec.Refused {
  if c <= 0.0 {
    raise @spec.Refused::Param("C must be > 0")
  }
  LogisticRegression::{
    c,
    max_iter,
    tol,
    coef: [],
    intercept: 0.0,
    fitted: false,
  }
}

///|
/// Fits binary logistic regression with optional sample weights.
pub fn LogisticRegression::fit(
  self : LogisticRegression,
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> LogisticRegression raise @spec.Refused {
  let (n, p, data) = @spec.to_flat_2d(x)
  if n != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  let dim = p + 1
  let lam = 1.0 / self.c
  let theta = Array::make(dim, 0.0)
  for _iter = 0; _iter < self.max_iter; _iter = _iter + 1 {
    let grad = Array::make(dim, 0.0)
    let hess = Array::make(dim * dim, 0.0)
    for i = 0; i < n; i = i + 1 {
      let base = i * p
      let mut z = theta[p]
      for j = 0; j < p; j = j + 1 {
        z += data[base + j] * theta[j]
      }
      let prob = sigmoid(z)
      let yi = y[i].to_double()
      let diff = prob - yi
      let w_i = prob * (1.0 - prob) + 1.0e-12
      for j = 0; j < p; j = j + 1 {
        let xij = data[base + j]
        grad[j] += diff * xij
        for k = j; k < p; k = k + 1 {
          let xik = data[base + k]
          hess[j * dim + k] += w_i * xij * xik
        }
        hess[j * dim + p] += w_i * xij
      }
      grad[p] += diff
      hess[p * dim + p] += w_i
    }
    for j = 0; j < p; j = j + 1 {
      grad[j] += lam * theta[j]
      hess[j * dim + j] += lam
      for k = 0; k < j; k = k + 1 {
        hess[j * dim + k] = hess[k * dim + j]
      }
    }
    for k = 0; k < p; k = k + 1 {
      hess[p * dim + k] = hess[k * dim + p]
    }
    let h_arr = @moonvec.array(hess) catch {
      _ => raise @spec.Refused::Shape("moonvec array error")
    }
    let h_nd = @moonvec.reshape(h_arr, [dim, dim]) catch {
      _ => raise @spec.Refused::Shape("moonvec reshape error")
    }
    let g_arr = @moonvec.array(grad) catch {
      _ => raise @spec.Refused::Shape("moonvec array error")
    }
    let g_nd = @moonvec.reshape(g_arr, [dim, 1]) catch {
      _ => raise @spec.Refused::Shape("moonvec reshape error")
    }
    let step = @linalg.solve(h_nd, g_nd) catch {
      _ => raise @spec.Refused::Convergence("linalg solve error")
    }
    let d = step.to_doubles() catch {
      _ => raise @spec.Refused::Shape("moonvec to_doubles error")
    }
    let mut max_step = 0.0
    for j = 0; j < dim; j = j + 1 {
      theta[j] -= d[j]
      let ad = d[j].abs()
      if ad > max_step {
        max_step = ad
      }
    }
    if max_step < self.tol {
      break
    }
  }
  let coef = Array::makei(p, fn(j) { theta[j] })
  LogisticRegression::{
    c: self.c,
    max_iter: self.max_iter,
    tol: self.tol,
    coef,
    intercept: theta[p],
    fitted: true,
  }
}

///|
pub fn LogisticRegression::predict_proba(
  self : LogisticRegression,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("LogisticRegression is not fitted")
  }
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.coef.length() {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let out = Array::make(rows * 2, 0.0)
  for i = 0; i < rows; i = i + 1 {
    let base = i * cols
    let mut z = self.intercept
    for j = 0; j < cols; j = j + 1 {
      z += data[base + j] * self.coef[j]
    }
    let p1 = sigmoid(z)
    out[i * 2] = 1.0 - p1
    out[i * 2 + 1] = p1
  }
  @spec.from_flat_2d(rows, 2, out)
}

///|
pub fn LogisticRegression::predict(
  self : LogisticRegression,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  let probs = self.predict_proba(x)
  let (rows, cols, pdata) = @spec.to_flat_2d(probs)
  let out = Array::make(rows, 0)
  for i = 0; i < rows; i = i + 1 {
    out[i] = if pdata[i * cols + 1] >= 0.5 { 1 } else { 0 }
  }
  out
}

///|
pub impl @spec.Classifier for LogisticRegression with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Classifier for LogisticRegression with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.Classifier for LogisticRegression with fn predict_proba(self, x) {
  self.predict_proba(x)
}

///|
pub impl @spec.AotCompilable for LogisticRegression with fn emit_mbt_predict(
  self,
  fn_name,
) {
  if !self.fitted {
    raise @spec.Refused::NotFitted("LogisticRegression is not fitted")
  }
  let sb = StringBuilder()
  sb.write_string("  let z = \{self.intercept}")
  for j = 0; j < self.coef.length(); j = j + 1 {
    sb.write_string(" + \{self.coef[j]} * x[\{j}]")
  }
  sb.write_string("\n  if z >= 0.0 { 1.0 } else { 0.0 }")
  @spec.to_moonbit_source(fn_name, sb.to_string())
}
