///|
fn softmax_row(logits : Array[Double], off : Int32, c : Int32) -> Array[Double] {
  let mut max_v = logits[off]
  for j = 1; j < c; j = j + 1 {
    if logits[off + j] > max_v {
      max_v = logits[off + j]
    }
  }
  let exps = Array::make(c, 0.0)
  let mut s = 0.0
  for j = 0; j < c; j = j + 1 {
    let e = @math.exp(logits[off + j] - max_v)
    exps[j] = e
    s += e
  }
  for j = 0; j < c; j = j + 1 {
    exps[j] /= s
  }
  exps
}

///|
/// Multiclass L2-regularized multinomial logistic regression solved via `moonopt/nlp::solve_bfgs`.
pub struct SoftmaxRegression {
  l2 : Double
  max_iter : Int32
  tol : Double
  n_classes : Int32
  in_dim : Int32
  weights : Array[Double]
  bias : Array[Double]
  fitted : Bool
}

///|
/// Creates an unfitted multinomial logistic classifier with L2 penalty `l2`, iteration cap and tolerance.
pub fn SoftmaxRegression::new(
  l2~ : Double = 0.1,
  max_iter~ : Int32 = 200,
  tol~ : Double = 1.0e-6,
) -> SoftmaxRegression raise @spec.Refused {
  if l2 < 0.0 || max_iter <= 0 || tol <= 0.0 {
    raise @spec.Refused::Param("SoftmaxRegression: invalid parameters")
  }
  {
    l2,
    max_iter,
    tol,
    n_classes: 0,
    in_dim: 0,
    weights: [],
    bias: [],
    fitted: false,
  }
}

///|
pub fn SoftmaxRegression::fit(
  self : SoftmaxRegression,
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> SoftmaxRegression raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n != y.length() || n < 2 {
    raise @spec.Refused::Shape("SoftmaxRegression::fit: invalid X/y")
  }
  let mut max_cls = 0
  for lbl in y {
    if lbl < 0 {
      raise @spec.Refused::Param("SoftmaxRegression: labels must be >= 0")
    }
    if lbl > max_cls {
      max_cls = lbl
    }
  }
  let c = max_cls + 1
  if c < 2 {
    raise @spec.Refused::Param("SoftmaxRegression: requires >= 2 classes")
  }
  let l2 = self.l2
  let nf = n.to_double()
  let n_w = c * d
  let obj = fn(params : Array[Double]) -> Double {
    let mut loss = 0.0
    for i = 0; i < n; i = i + 1 {
      let logits = Array::make(c, 0.0)
      for k = 0; k < c; k = k + 1 {
        let mut z = params[n_w + k]
        for j = 0; j < d; j = j + 1 {
          z += params[k * d + j] * data[i * d + j]
        }
        logits[k] = z
      }
      let probs = softmax_row(logits, 0, c)
      let p = probs[y[i]].max(1.0e-15)
      loss -= @math.ln(p)
    }
    loss /= nf
    for idx = 0; idx < n_w; idx = idx + 1 {
      loss += 0.5 * l2 * params[idx] * params[idx]
    }
    loss
  }
  let grad = fn(params : Array[Double]) -> Array[Double] {
    let g = Array::make(n_w + c, 0.0)
    let inv_n = 1.0 / nf
    for i = 0; i < n; i = i + 1 {
      let logits = Array::make(c, 0.0)
      for k = 0; k < c; k = k + 1 {
        let mut z = params[n_w + k]
        for j = 0; j < d; j = j + 1 {
          z += params[k * d + j] * data[i * d + j]
        }
        logits[k] = z
      }
      let probs = softmax_row(logits, 0, c)
      for k = 0; k < c; k = k + 1 {
        let diff = (probs[k] - (if k == y[i] { 1.0 } else { 0.0 })) * inv_n
        g[n_w + k] += diff
        for j = 0; j < d; j = j + 1 {
          g[k * d + j] += diff * data[i * d + j]
        }
      }
    }
    for idx = 0; idx < n_w; idx = idx + 1 {
      g[idx] += l2 * params[idx]
    }
    g
  }
  let init = Array::make(n_w + c, 0.0)
  let res = @nlp.solve_bfgs(
    obj,
    grad,
    init,
    max_iter=self.max_iter,
    tol=self.tol,
  )
  let weights = Array::makei(n_w, i => res.x[i])
  let bias = Array::makei(c, k => res.x[n_w + k])
  {
    l2: self.l2,
    max_iter: self.max_iter,
    tol: self.tol,
    n_classes: c,
    in_dim: d,
    weights,
    bias,
    fitted: true,
  }
}

///|
pub fn SoftmaxRegression::predict_proba(
  self : SoftmaxRegression,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("SoftmaxRegression is not fitted")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  if d != self.in_dim {
    raise @spec.Refused::Shape("SoftmaxRegression: feature dimension mismatch")
  }
  let c = self.n_classes
  let out = Array::make(n * c, 0.0)
  for i = 0; i < n; i = i + 1 {
    let logits = Array::make(c, 0.0)
    for k = 0; k < c; k = k + 1 {
      let mut z = self.bias[k]
      for j = 0; j < d; j = j + 1 {
        z += self.weights[k * d + j] * data[i * d + j]
      }
      logits[k] = z
    }
    let probs = softmax_row(logits, 0, c)
    for k = 0; k < c; k = k + 1 {
      out[i * c + k] = probs[k]
    }
  }
  @spec.from_flat_2d(n, c, out)
}

///|
pub fn SoftmaxRegression::predict(
  self : SoftmaxRegression,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  let (n, c, pdata) = @spec.to_flat_2d(self.predict_proba(x))
  let out = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let mut best_k = 0
    let mut best_p = pdata[i * c]
    for k = 1; k < c; k = k + 1 {
      if pdata[i * c + k] > best_p {
        best_p = pdata[i * c + k]
        best_k = k
      }
    }
    out[i] = best_k
  }
  out
}

///|
pub impl @spec.Classifier for SoftmaxRegression with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Classifier for SoftmaxRegression with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.Classifier for SoftmaxRegression with fn predict_proba(self, x) {
  self.predict_proba(x)
}

///|
/// Gaussian Naive Bayes classifier with variance smoothing.
pub struct GaussianNB {
  var_smoothing : Double
  classes : Array[Int32]
  priors : Array[Double]
  means : Array[Array[Double]]
  vars : Array[Array[Double]]
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates an unfitted Gaussian naive Bayes classifier with variance smoothing `var_smoothing`.
pub fn GaussianNB::new(var_smoothing~ : Double = 1.0e-9) -> GaussianNB {
  {
    var_smoothing,
    classes: [],
    priors: [],
    means: [],
    vars: [],
    in_dim: 0,
    fitted: false,
  }
}

///|
pub fn GaussianNB::fit(
  self : GaussianNB,
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> GaussianNB raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n != y.length() || n == 0 {
    raise @spec.Refused::Shape("GaussianNB::fit: invalid X/y")
  }
  let mut max_var = 0.0
  for j = 0; j < d; j = j + 1 {
    let mut m = 0.0
    for i = 0; i < n; i = i + 1 {
      m += data[i * d + j]
    }
    m /= n.to_double()
    let mut v = 0.0
    for i = 0; i < n; i = i + 1 {
      let df = data[i * d + j] - m
      v += df * df
    }
    v /= n.to_double()
    if v > max_var {
      max_var = v
    }
  }
  let eps = self.var_smoothing * max_var.max(1.0)
  let groups : Map[Int32, Array[Int32]] = Map([])
  for i = 0; i < n; i = i + 1 {
    match groups.get(y[i]) {
      Some(arr) => arr.push(i)
      None => groups[y[i]] = [i]
    }
  }
  let classes : Array[Int32] = []
  for c, _ in groups {
    classes.push(c)
  }
  classes.sort()
  let priors : Array[Double] = []
  let means : Array[Array[Double]] = []
  let vars : Array[Array[Double]] = []
  for c in classes {
    let idxs = groups[c]
    let cnt = idxs.length().to_double()
    priors.push(cnt / n.to_double())
    let cm = Array::make(d, 0.0)
    let cv = Array::make(d, eps)
    for j = 0; j < d; j = j + 1 {
      let mut m = 0.0
      for i in idxs {
        m += data[i * d + j]
      }
      m /= cnt
      cm[j] = m
      let mut v = 0.0
      for i in idxs {
        let df = data[i * d + j] - m
        v += df * df
      }
      cv[j] = v / cnt + eps
    }
    means.push(cm)
    vars.push(cv)
  }
  {
    var_smoothing: self.var_smoothing,
    classes,
    priors,
    means,
    vars,
    in_dim: d,
    fitted: true,
  }
}

///|
pub fn GaussianNB::predict_proba(
  self : GaussianNB,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("GaussianNB is not fitted")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  if d != self.in_dim {
    raise @spec.Refused::Shape("GaussianNB: feature dimension mismatch")
  }
  let nc = self.classes.length()
  let out = Array::make(n * nc, 0.0)
  for i = 0; i < n; i = i + 1 {
    let log_j = Array::make(nc, 0.0)
    for k = 0; k < nc; k = k + 1 {
      let mut s = @math.ln(self.priors[k])
      for j = 0; j < d; j = j + 1 {
        let v = self.vars[k][j]
        let df = data[i * d + j] - self.means[k][j]
        s -= 0.5 * (@math.ln(2.0 * @math.PI * v) + df * df / v)
      }
      log_j[k] = s
    }
    let probs = softmax_row(log_j, 0, nc)
    for k = 0; k < nc; k = k + 1 {
      out[i * nc + k] = probs[k]
    }
  }
  @spec.from_flat_2d(n, nc, out)
}

///|
pub fn GaussianNB::predict(
  self : GaussianNB,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  let (n, nc, pdata) = @spec.to_flat_2d(self.predict_proba(x))
  let out = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let mut best_k = 0
    let mut best_p = pdata[i * nc]
    for k = 1; k < nc; k = k + 1 {
      if pdata[i * nc + k] > best_p {
        best_p = pdata[i * nc + k]
        best_k = k
      }
    }
    out[i] = self.classes[best_k]
  }
  out
}

///|
pub impl @spec.Classifier for GaussianNB with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Classifier for GaussianNB with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.Classifier for GaussianNB with fn predict_proba(self, x) {
  self.predict_proba(x)
}
