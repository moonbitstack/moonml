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
) -> (Array[Double], Double) raise @spec.Refused {
  let (n, p, x_mean, y_mean, xc, yc) = center_xy(x, y)
  let gram = Array::make(p * p, 0.0)
  let rhs = Array::make(p, 0.0)
  for j = 0; j < p; j = j + 1 {
    let mut r = 0.0
    for i = 0; i < n; i = i + 1 {
      r += xc[i * p + j] * yc[i]
    }
    rhs[j] = r
    for k = j; k < p; k = k + 1 {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        s += xc[i * p + j] * xc[i * p + k]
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
pub fn OLS::fit(
  _self : OLS,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> OLS raise @spec.Refused {
  let (coef, intercept) = solve_ridge_raw(x, y, 1.0e-12)
  OLS::{ coef, intercept, fitted: true, }
}

///|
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
pub fn Ridge::fit(
  self : Ridge,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> Ridge raise @spec.Refused {
  let (coef, intercept) = solve_ridge_raw(x, y, self.alpha)
  Ridge::{ alpha: self.alpha, coef, intercept, fitted: true, }
}

///|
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
fn sigmoid(z : Double) -> Double {
  if z >= 0.0 {
    1.0 / (1.0 + @math.exp(-z))
  } else {
    let e = @math.exp(z)
    e / (1.0 + e)
  }
}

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
/// Two-layer perceptron regressor with one hidden layer trained by backpropagation and a seeded initialisation.
pub struct ShallowMLP {
  hidden : Int32
  lr : Double
  epochs : Int32
  seed : Int32
  w1 : Array[Double]
  b1 : Array[Double]
  w2 : Array[Double]
  b2 : Double
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates an unfitted shallow perceptron with `hidden` units (default `8`), learning rate `lr` (default `0.05`), `epochs` (default `300`) and `seed` (default `42`).
pub fn ShallowMLP::new(
  hidden~ : Int32 = 8,
  lr~ : Double = 0.05,
  epochs~ : Int32 = 300,
  seed~ : Int32 = 42,
) -> ShallowMLP raise @spec.Refused {
  if hidden <= 0 || lr <= 0.0 || epochs <= 0 {
    raise @spec.Refused::Param("invalid ShallowMLP parameters")
  }
  ShallowMLP::{
    hidden,
    lr,
    epochs,
    seed,
    w1: [],
    b1: [],
    w2: [],
    b2: 0.0,
    in_dim: 0,
    fitted: false,
  }
}

///|
pub fn ShallowMLP::fit(
  self : ShallowMLP,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> ShallowMLP raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  let h = self.hidden
  let rng = @moonrand.seeded(
    Bytes::makei(4, fn(i) { ((self.seed >> (i * 8)) & 0xFF).to_byte() }),
  )
  let w1 = Array::makei(d * h, fn(_) {
    @moonrand.normalvariate(rng, mu=0.0, sigma=0.2)
  })
  let b1 = Array::make(h, 0.0)
  let w2 = Array::makei(h, fn(_) {
    @moonrand.normalvariate(rng, mu=0.0, sigma=0.2)
  })
  let mut b2 = 0.0
  let nf = n.to_double()
  for _ep = 0; _ep < self.epochs; _ep = _ep + 1 {
    let gw1 = Array::make(d * h, 0.0)
    let gb1 = Array::make(h, 0.0)
    let gw2 = Array::make(h, 0.0)
    let mut gb2 = 0.0
    for i = 0; i < n; i = i + 1 {
      let base = i * d
      let hid = Array::make(h, 0.0)
      let mut pred = b2
      for k = 0; k < h; k = k + 1 {
        let mut z = b1[k]
        for j = 0; j < d; j = j + 1 {
          z += data[base + j] * w1[j * h + k]
        }
        let act = @math.tanh(z)
        hid[k] = act
        pred += act * w2[k]
      }
      let err = 2.0 * (pred - y[i]) / nf
      gb2 += err
      for k = 0; k < h; k = k + 1 {
        gw2[k] += err * hid[k]
        let dz = err * w2[k] * (1.0 - hid[k] * hid[k])
        gb1[k] += dz
        for j = 0; j < d; j = j + 1 {
          gw1[j * h + k] += dz * data[base + j]
        }
      }
    }
    b2 -= self.lr * gb2
    for k = 0; k < h; k = k + 1 {
      w2[k] -= self.lr * gw2[k]
      b1[k] -= self.lr * gb1[k]
      for j = 0; j < d; j = j + 1 {
        w1[j * h + k] -= self.lr * gw1[j * h + k]
      }
    }
  }
  ShallowMLP::{
    hidden: self.hidden,
    lr: self.lr,
    epochs: self.epochs,
    seed: self.seed,
    w1,
    b1,
    w2,
    b2,
    in_dim: d,
    fitted: true,
  }
}

///|
pub fn ShallowMLP::predict(
  self : ShallowMLP,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("ShallowMLP is not fitted")
  }
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.in_dim {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let out = Array::make(rows, self.b2)
  for i = 0; i < rows; i = i + 1 {
    let base = i * cols
    let mut pred = self.b2
    for k = 0; k < self.hidden; k = k + 1 {
      let mut z = self.b1[k]
      for j = 0; j < self.in_dim; j = j + 1 {
        z += data[base + j] * self.w1[j * self.hidden + k]
      }
      pred += @math.tanh(z) * self.w2[k]
    }
    out[i] = pred
  }
  out
}

///|
pub impl @spec.Regressor for ShallowMLP with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for ShallowMLP with fn predict(self, x) {
  self.predict(x)
}
