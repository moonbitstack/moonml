///|
/// Distribution-free Split Conformal Regression guaranteeing finite-sample `1 - alpha` coverage.
pub struct SplitConformalRegressor {
  alpha : Double
  q_hat : Double
}

///|
/// Create a `SplitConformalRegressor` targeting miscoverage rate `alpha` in `(0, 1)`.
pub fn SplitConformalRegressor::new(
  alpha~ : Double = 0.1,
) -> SplitConformalRegressor raise @spec.Refused {
  if alpha <= 0.0 || alpha >= 1.0 {
    raise @spec.Refused::Param("SplitConformal alpha must be in (0, 1)")
  }
  { alpha, q_hat: 0.0, }
}

///|
/// Calibrate absolute residual quantile `q_hat` at rank `ceil((n + 1) * (1 - alpha))`.
pub fn SplitConformalRegressor::calibrate(
  self : SplitConformalRegressor,
  y_cal : ArrayView[Double],
  y_pred_cal : ArrayView[Double],
) -> SplitConformalRegressor raise @spec.Refused {
  let n = y_cal.length()
  if n == 0 || y_pred_cal.length() != n {
    raise @spec.Refused::Shape("calibration arrays must match and be non-empty")
  }
  let scores = Array::makei(n, fn(i) { (y_cal[i] - y_pred_cal[i]).abs() })
  scores.sort()
  let raw_rank = ((n + 1).to_double() * (1.0 - self.alpha)).ceil().to_int()
  let idx = if raw_rank < 1 {
    0
  } else if raw_rank > n {
    n - 1
  } else {
    raw_rank - 1
  }
  { alpha: self.alpha, q_hat: scores[idx], }
}

///|
/// Predict `(lower, upper)` conformal intervals around point forecasts `y_pred`.
pub fn SplitConformalRegressor::predict_interval(
  self : SplitConformalRegressor,
  y_pred : ArrayView[Double],
) -> Array[(Double, Double)] {
  Array::makei(y_pred.length(), fn(i) {
    (y_pred[i] - self.q_hat, y_pred[i] + self.q_hat)
  })
}

///|
/// Conformalized Quantile Regression (CQR) producing heteroscedastic adaptive intervals.
pub struct ConformalizedQuantileRegressor {
  alpha : Double
  q_hat : Double
}

///|
/// Creates a conformalized quantile regressor with miscoverage rate `alpha`.
pub fn ConformalizedQuantileRegressor::new(
  alpha~ : Double = 0.1,
) -> ConformalizedQuantileRegressor raise @spec.Refused {
  if alpha <= 0.0 || alpha >= 1.0 {
    raise @spec.Refused::Param("CQR alpha must be in (0, 1)")
  }
  { alpha, q_hat: 0.0, }
}

///|
/// Calibrate CQR conformity score `max(lo - y, y - hi)`.
pub fn ConformalizedQuantileRegressor::calibrate(
  self : ConformalizedQuantileRegressor,
  y_cal : ArrayView[Double],
  lo_cal : ArrayView[Double],
  hi_cal : ArrayView[Double],
) -> ConformalizedQuantileRegressor raise @spec.Refused {
  let n = y_cal.length()
  if n == 0 || lo_cal.length() != n || hi_cal.length() != n {
    raise @spec.Refused::Shape("CQR calibration arrays must match")
  }
  let scores = Array::makei(n, fn(i) {
    let a = lo_cal[i] - y_cal[i]
    let b = y_cal[i] - hi_cal[i]
    if a > b {
      a
    } else {
      b
    }
  })
  scores.sort()
  let raw_rank = ((n + 1).to_double() * (1.0 - self.alpha)).ceil().to_int()
  let idx = if raw_rank < 1 {
    0
  } else if raw_rank > n {
    n - 1
  } else {
    raw_rank - 1
  }
  { alpha: self.alpha, q_hat: scores[idx], }
}

///|
/// Return adjusted adaptive `(lo - q_hat, hi + q_hat)` intervals.
pub fn ConformalizedQuantileRegressor::predict_interval(
  self : ConformalizedQuantileRegressor,
  lo_pred : ArrayView[Double],
  hi_pred : ArrayView[Double],
) -> Array[(Double, Double)] {
  Array::makei(lo_pred.length(), fn(i) {
    (lo_pred[i] - self.q_hat, hi_pred[i] + self.q_hat)
  })
}

///|
/// Adaptive Prediction Sets (APS) classification conformal predictor.
pub struct AdaptivePredictionSets {
  alpha : Double
  q_hat : Double
}

///|
/// Creates an adaptive prediction-set calibrator with miscoverage rate `alpha`.
pub fn AdaptivePredictionSets::new(
  alpha~ : Double = 0.1,
) -> AdaptivePredictionSets raise @spec.Refused {
  if alpha <= 0.0 || alpha >= 1.0 {
    raise @spec.Refused::Param("APS alpha must be in (0, 1)")
  }
  { alpha, q_hat: 1.0, }
}

///|
/// Calibrate APS cumulative probability mass threshold on held-out class probabilities.
pub fn AdaptivePredictionSets::calibrate(
  self : AdaptivePredictionSets,
  y_cal : ArrayView[Int32],
  probs_cal : Array[Array[Double]],
) -> AdaptivePredictionSets raise @spec.Refused {
  let n = y_cal.length()
  if n == 0 || probs_cal.length() != n {
    raise @spec.Refused::Shape("APS calibration lengths must match")
  }
  let scores = Array::makei(n, fn(i) {
    let row = probs_cal[i]
    let target = y_cal[i]
    let order = Array::makei(row.length(), fn(j) { j })
    order.sort_by(fn(a, b) {
      if row[b] < row[a] {
        -1
      } else if row[b] > row[a] {
        1
      } else {
        0
      }
    })
    let mut mass = 0.0
    for c in order {
      mass += row[c]
      if c == target {
        break
      }
    }
    mass
  })
  scores.sort()
  let raw_rank = ((n + 1).to_double() * (1.0 - self.alpha)).ceil().to_int()
  let idx = if raw_rank < 1 {
    0
  } else if raw_rank > n {
    n - 1
  } else {
    raw_rank - 1
  }
  { alpha: self.alpha, q_hat: scores[idx], }
}

///|
/// Predict minimal label sets whose cumulative probability reaches `q_hat`.
pub fn AdaptivePredictionSets::predict_set(
  self : AdaptivePredictionSets,
  probs : Array[Double],
) -> Array[Int32] {
  let order = Array::makei(probs.length(), fn(j) { j })
  order.sort_by(fn(a, b) {
    if probs[b] < probs[a] {
      -1
    } else if probs[b] > probs[a] {
      1
    } else {
      0
    }
  })
  let out : Array[Int32] = []
  let mut mass = 0.0
  for c in order {
    out.push(c)
    mass += probs[c]
    if mass >= self.q_hat {
      break
    }
  }
  out
}

///|
/// Adaptive Conformal Inference (ACI) online miscoverage rate controller for drifting streams.
pub struct AdaptiveConformalInference {
  target_alpha : Double
  gamma : Double
  mut current_alpha : Double
}

///|
/// Creates an adaptive conformal tracker with `target_alpha` and step size `gamma`.
pub fn AdaptiveConformalInference::new(
  target_alpha~ : Double = 0.1,
  gamma~ : Double = 0.05,
) -> AdaptiveConformalInference {
  { target_alpha, gamma, current_alpha: target_alpha, }
}

///|
/// Update `current_alpha` after observing whether the previous label was covered (`covered=true/false`).
pub fn AdaptiveConformalInference::update(
  self : AdaptiveConformalInference,
  covered : Bool,
) -> Double {
  let err_t = if covered { 0.0 } else { 1.0 }
  let next = self.current_alpha + self.gamma * (self.target_alpha - err_t)
  self.current_alpha = if next < 0.001 {
    0.001
  } else if next > 0.999 {
    0.999
  } else {
    next
  }
  self.current_alpha
}

///|
/// Empirical coverage fraction of `(lower, upper)` intervals against `y_true`.
pub fn empirical_coverage(
  y_true : ArrayView[Double],
  intervals : Array[(Double, Double)],
) -> Double {
  let n = y_true.length()
  if n == 0 || intervals.length() != n {
    return 0.0
  }
  let mut hits = 0
  for i = 0; i < n; i = i + 1 {
    let (lo, hi) = intervals[i]
    if y_true[i] >= lo && y_true[i] <= hi {
      hits = hits + 1
    }
  }
  hits.to_double() / n.to_double()
}
