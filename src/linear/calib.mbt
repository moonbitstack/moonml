// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
