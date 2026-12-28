///|
#derive(Eq, @debug.Debug)
pub(all) enum Kernel {
  /// Kernel function used by the kernel SVM estimators.
  Linear
  Poly(Int32, Double, Double)
  Rbf(Double)
  Sigmoid(Double, Double)
}

///|
fn eval_kernel(
  k : Kernel,
  a : Array[Double],
  a_off : Int32,
  b : Array[Double],
  b_off : Int32,
  dim : Int32,
) -> Double {
  match k {
    Linear => {
      let mut s = 0.0
      for j = 0; j < dim; j = j + 1 {
        s += a[a_off + j] * b[b_off + j]
      }
      s
    }
    Poly(deg, gamma, coef0) => {
      let mut s = 0.0
      for j = 0; j < dim; j = j + 1 {
        s += a[a_off + j] * b[b_off + j]
      }
      @math.pow(gamma * s + coef0, deg.to_double())
    }
    Rbf(gamma) => {
      let mut d2 = 0.0
      for j = 0; j < dim; j = j + 1 {
        let d = a[a_off + j] - b[b_off + j]
        d2 += d * d
      }
      @math.exp(-gamma * d2)
    }
    Sigmoid(gamma, coef0) => {
      let mut s = 0.0
      for j = 0; j < dim; j = j + 1 {
        s += a[a_off + j] * b[b_off + j]
      }
      @math.tanh(gamma * s + coef0)
    }
  }
}

///|
/// Kernel Support Vector Classifier trained with simplified SMO dual optimization.
pub struct SVC {
  c : Double
  kernel : Kernel
  tol : Double
  max_iter : Int32
  alphas : Array[Double]
  y_sv : Array[Double]
  x_sv : Array[Double]
  n_sv : Int32
  in_dim : Int32
  b : Double
  fitted : Bool
}

///|
/// Creates an unfitted kernel SVM classifier with penalty `c`, `kernel`, tolerance and iteration cap.
pub fn SVC::new(
  c~ : Double = 1.0,
  kernel~ : Kernel = Kernel::Rbf(0.5),
  tol~ : Double = 1.0e-4,
  max_iter~ : Int32 = 300,
) -> SVC raise @spec.Refused {
  if c <= 0.0 || tol <= 0.0 || max_iter <= 0 {
    raise @spec.Refused::Param("SVC: invalid hyperparameters")
  }
  {
    c,
    kernel,
    tol,
    max_iter,
    alphas: [],
    y_sv: [],
    x_sv: [],
    n_sv: 0,
    in_dim: 0,
    b: 0.0,
    fitted: false,
  }
}

///|
pub fn SVC::fit(
  self : SVC,
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> SVC raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n != y.length() || n < 2 {
    raise @spec.Refused::Shape("SVC::fit: invalid X/y dimensions")
  }
  let ys = Array::makei(n, i => if y[i] > 0 { 1.0 } else { -1.0 })
  let kmat = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = i; j < n; j = j + 1 {
      let kv = eval_kernel(self.kernel, data, i * d, data, j * d, d)
      kmat[i * n + j] = kv
      kmat[j * n + i] = kv
    }
  }
  let alphas = Array::make(n, 0.0)
  let mut b = 0.0
  let mut passes = 0
  let mut iter = 0
  while passes < 8 && iter < self.max_iter {
    let mut changed = 0
    for i = 0; i < n; i = i + 1 {
      let mut fi = b
      for k = 0; k < n; k = k + 1 {
        fi += alphas[k] * ys[k] * kmat[k * n + i]
      }
      let ei = fi - ys[i]
      if (ys[i] * ei < -self.tol && alphas[i] < self.c) ||
        (ys[i] * ei > self.tol && alphas[i] > 0.0) {
        let j = (i + 1 + iter) % n
        if j == i {
          continue
        }
        let mut fj = b
        for k = 0; k < n; k = k + 1 {
          fj += alphas[k] * ys[k] * kmat[k * n + j]
        }
        let ej = fj - ys[j]
        let ai_old = alphas[i]
        let aj_old = alphas[j]
        let (l, h) = if ys[i] != ys[j] {
          ((aj_old - ai_old).max(0.0), (self.c + aj_old - ai_old).min(self.c))
        } else {
          ((ai_old + aj_old - self.c).max(0.0), (ai_old + aj_old).min(self.c))
        }
        if l >= h - 1.0e-12 {
          continue
        }
        let eta = 2.0 * kmat[i * n + j] - kmat[i * n + i] - kmat[j * n + j]
        if eta >= -1.0e-12 {
          continue
        }
        let mut aj = aj_old - ys[j] * (ei - ej) / eta
        if aj > h {
          aj = h
        } else if aj < l {
          aj = l
        }
        if (aj - aj_old).abs() < 1.0e-7 {
          continue
        }
        let ai = ai_old + ys[i] * ys[j] * (aj_old - aj)
        let b1 = b -
          ei -
          ys[i] * (ai - ai_old) * kmat[i * n + i] -
          ys[j] * (aj - aj_old) * kmat[i * n + j]
        let b2 = b -
          ej -
          ys[i] * (ai - ai_old) * kmat[i * n + j] -
          ys[j] * (aj - aj_old) * kmat[j * n + j]
        alphas[i] = ai
        alphas[j] = aj
        b = if ai > 0.0 && ai < self.c {
          b1
        } else if aj > 0.0 && aj < self.c {
          b2
        } else {
          0.5 * (b1 + b2)
        }
        changed += 1
      }
    }
    iter += 1
    if changed == 0 {
      passes += 1
    } else {
      passes = 0
    }
  }
  let sv_a : Array[Double] = []
  let sv_y : Array[Double] = []
  let sv_x : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    if alphas[i] > 1.0e-9 {
      sv_a.push(alphas[i])
      sv_y.push(ys[i])
      for j = 0; j < d; j = j + 1 {
        sv_x.push(data[i * d + j])
      }
    }
  }
  {
    c: self.c,
    kernel: self.kernel,
    tol: self.tol,
    max_iter: self.max_iter,
    alphas: sv_a,
    y_sv: sv_y,
    x_sv: sv_x,
    n_sv: sv_y.length(),
    in_dim: d,
    b,
    fitted: true,
  }
}

///|
/// Returns signed decision scores for each row of `x`.
pub fn SVC::decision_function(
  self : SVC,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("SVC is not fitted")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  if d != self.in_dim {
    raise @spec.Refused::Shape("SVC: feature dimension mismatch")
  }
  let out = Array::make(n, self.b)
  for i = 0; i < n; i = i + 1 {
    let mut s = self.b
    for k = 0; k < self.n_sv; k = k + 1 {
      s += self.alphas[k] *
        self.y_sv[k] *
        eval_kernel(self.kernel, self.x_sv, k * d, data, i * d, d)
    }
    out[i] = s
  }
  out
}

///|
pub fn SVC::predict_proba(
  self : SVC,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  let dec = self.decision_function(x)
  let out = Array::make(dec.length() * 2, 0.0)
  for i = 0; i < dec.length(); i = i + 1 {
    let p1 = sigmoid(dec[i])
    out[i * 2] = 1.0 - p1
    out[i * 2 + 1] = p1
  }
  @spec.from_flat_2d(dec.length(), 2, out)
}

///|
pub fn SVC::predict(
  self : SVC,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  let dec = self.decision_function(x)
  dec.map(v => if v >= 0.0 { 1 } else { 0 })
}

///|
pub impl @spec.Classifier for SVC with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Classifier for SVC with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.Classifier for SVC with fn predict_proba(self, x) {
  self.predict_proba(x)
}

///|
/// Kernel Support Vector Regressor (epsilon-insensitive dual solved by coordinate ascent).
pub struct SVR {
  c : Double
  eps : Double
  kernel : Kernel
  max_iter : Int32
  coef_dual : Array[Double]
  x_train : Array[Double]
  n_train : Int32
  in_dim : Int32
  b : Double
  fitted : Bool
}

///|
/// Creates an unfitted kernel SVM regressor with penalty `c`, epsilon tube `eps`, `kernel` and iteration cap.
pub fn SVR::new(
  c~ : Double = 1.0,
  eps~ : Double = 0.1,
  kernel~ : Kernel = Kernel::Rbf(0.5),
  max_iter~ : Int32 = 250,
) -> SVR raise @spec.Refused {
  if c <= 0.0 || eps < 0.0 || max_iter <= 0 {
    raise @spec.Refused::Param("SVR: invalid hyperparameters")
  }
  {
    c,
    eps,
    kernel,
    max_iter,
    coef_dual: [],
    x_train: [],
    n_train: 0,
    in_dim: 0,
    b: 0.0,
    fitted: false,
  }
}

///|
pub fn SVR::fit(
  self : SVR,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> SVR raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n != y.length() || n == 0 {
    raise @spec.Refused::Shape("SVR::fit: invalid X/y")
  }
  let kmat = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = i; j < n; j = j + 1 {
      let kv = eval_kernel(self.kernel, data, i * d, data, j * d, d)
      kmat[i * n + j] = kv
      kmat[j * n + i] = kv
    }
  }
  let beta = Array::make(n, 0.0)
  let mut y_mean = 0.0
  for v in y {
    y_mean += v
  }
  y_mean /= n.to_double()
  let mut b = y_mean
  for _it = 0; _it < self.max_iter; _it = _it + 1 {
    for i = 0; i < n; i = i + 1 {
      let mut pred = b
      for k = 0; k < n; k = k + 1 {
        pred += beta[k] * kmat[k * n + i]
      }
      let residual = y[i] - pred
      let kii = kmat[i * n + i] + 1.0e-12
      let step = if residual > self.eps {
        (residual - self.eps) / kii
      } else if residual < -self.eps {
        (residual + self.eps) / kii
      } else {
        0.0
      }
      let mut nb = beta[i] + step
      if nb > self.c {
        nb = self.c
      } else if nb < -self.c {
        nb = -self.c
      }
      beta[i] = nb
    }
    // Refresh bias from average residual
    let mut bsum = 0.0
    for i = 0; i < n; i = i + 1 {
      let mut f = 0.0
      for k = 0; k < n; k = k + 1 {
        f += beta[k] * kmat[k * n + i]
      }
      bsum += y[i] - f
    }
    b = bsum / n.to_double()
  }
  {
    c: self.c,
    eps: self.eps,
    kernel: self.kernel,
    max_iter: self.max_iter,
    coef_dual: beta,
    x_train: data.copy(),
    n_train: n,
    in_dim: d,
    b,
    fitted: true,
  }
}

///|
pub fn SVR::predict(
  self : SVR,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("SVR is not fitted")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  if d != self.in_dim {
    raise @spec.Refused::Shape("SVR: feature dimension mismatch")
  }
  let out = Array::make(n, self.b)
  for i = 0; i < n; i = i + 1 {
    let mut s = self.b
    for k = 0; k < self.n_train; k = k + 1 {
      s += self.coef_dual[k] *
        eval_kernel(self.kernel, self.x_train, k * d, data, i * d, d)
    }
    out[i] = s
  }
  out
}

///|
pub impl @spec.Regressor for SVR with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for SVR with fn predict(self, x) {
  self.predict(x)
}
