///|
/// Platt sigmoid probability calibrator mapping raw decision scores into calibrated probabilities.
pub struct Calibrator {
  scale : Double
  bias : Double
}

///|
/// Fit Platt scaling parameters `(scale, bias)` minimizing binary log loss via gradient descent.
pub fn Calibrator::fit_platt(
  scores : ArrayView[Double],
  labels : ArrayView[Int32],
  lr~ : Double = 0.1,
  iters~ : Int32 = 200,
) -> Calibrator raise @spec.Refused {
  let n = scores.length()
  if n == 0 || labels.length() != n {
    raise @spec.Refused::Shape("Calibrator::fit_platt: mismatched inputs")
  }
  let mut a = 1.0
  let mut b = 0.0
  for _it = 0; _it < iters; _it = _it + 1 {
    let mut ga = 0.0
    let mut gb = 0.0
    for i = 0; i < n; i = i + 1 {
      let z = a * scores[i] + b
      let p = 1.0 / (1.0 + @math.exp(-z))
      let diff = p - labels[i].to_double()
      ga += diff * scores[i]
      gb += diff
    }
    a -= lr * ga / n.to_double()
    b -= lr * gb / n.to_double()
  }
  { scale: a, bias: b, }
}

///|
/// Transform raw scores into calibrated probabilities in `(0, 1)`.
pub fn Calibrator::predict_proba(
  self : Calibrator,
  scores : ArrayView[Double],
) -> Array[Double] {
  Array::makei(scores.length(), i => {
    1.0 / (1.0 + @math.exp(-(self.scale * scores[i] + self.bias)))
  })
}

///|
/// Multi-output regressor wrapping one independent `Ridge` per target column.
pub struct MultiOutReg {
  models : Array[Ridge]
}

///|
/// Fit independent Ridge regressors for each column of `ys` (`[n_samples, n_targets]`).
pub fn MultiOutReg::fit(
  x : @moonvec.NDArray,
  ys : @moonvec.NDArray,
  alpha~ : Double = 1.0,
) -> MultiOutReg raise @spec.Refused {
  let (n, m, ydata) = @spec.to_flat_2d(ys)
  let models : Array[Ridge] = []
  for j = 0; j < m; j = j + 1 {
    let col = Array::makei(n, i => ydata[i * m + j])
    models.push(Ridge::new(alpha~).fit(x, col))
  }
  { models, }
}

///|
/// Predict `[n_samples, n_targets]` matrix.
pub fn MultiOutReg::predict(
  self : MultiOutReg,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  let (n, _, _) = @spec.to_flat_2d(x)
  let m = self.models.length()
  let out = Array::make(n * m, 0.0)
  for j = 0; j < m; j = j + 1 {
    let pj = self.models[j].predict(x)
    for i = 0; i < n; i = i + 1 {
      out[i * m + j] = pj[i]
    }
  }
  @spec.from_flat_2d(n, m, out)
}

///|
/// Ordered regressor chain passing previous target predictions as extra features.
pub struct RegressorChain {
  models : Array[Ridge]
}

///|
/// Fit a sequential `RegressorChain` across columns of `ys`.
pub fn RegressorChain::fit(
  x : @moonvec.NDArray,
  ys : @moonvec.NDArray,
  alpha~ : Double = 1.0,
) -> RegressorChain raise @spec.Refused {
  let (n, d, xdata) = @spec.to_flat_2d(x)
  let (_, m, ydata) = @spec.to_flat_2d(ys)
  let models : Array[Ridge] = []
  let mut cur_d = d
  let mut cur = xdata.copy()
  for j = 0; j < m; j = j + 1 {
    let xm = @spec.from_flat_2d(n, cur_d, cur)
    let col = Array::makei(n, i => ydata[i * m + j])
    let model = Ridge::new(alpha~).fit(xm, col)
    models.push(model)
    let next = Array::make(n * (cur_d + 1), 0.0)
    for i = 0; i < n; i = i + 1 {
      for c = 0; c < cur_d; c = c + 1 {
        next[i * (cur_d + 1) + c] = cur[i * cur_d + c]
      }
      next[i * (cur_d + 1) + cur_d] = col[i]
    }
    cur = next
    cur_d += 1
  }
  { models, }
}

///|
/// Predict chained targets sequentially.
pub fn RegressorChain::predict(
  self : RegressorChain,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  let (n, d, xdata) = @spec.to_flat_2d(x)
  let m = self.models.length()
  let out = Array::make(n * m, 0.0)
  let mut cur_d = d
  let mut cur = xdata.copy()
  for j = 0; j < m; j = j + 1 {
    let xm = @spec.from_flat_2d(n, cur_d, cur)
    let pj = self.models[j].predict(xm)
    let next = Array::make(n * (cur_d + 1), 0.0)
    for i = 0; i < n; i = i + 1 {
      out[i * m + j] = pj[i]
      for c = 0; c < cur_d; c = c + 1 {
        next[i * (cur_d + 1) + c] = cur[i * cur_d + c]
      }
      next[i * (cur_d + 1) + cur_d] = pj[i]
    }
    cur = next
    cur_d += 1
  }
  @spec.from_flat_2d(n, m, out)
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
