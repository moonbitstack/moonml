// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Reduction strategy for tabular time-series multi-step forecasting.
#derive(Eq, @debug.Debug)
pub(all) enum ForecastMode {
  Recursive
  Direct
  DirRec
}

///|
/// Build supervised lag matrix `(X, y)` from a univariate series without future leakage.
pub fn lag_features(
  series : ArrayView[Double],
  lags : Int32,
  horizon~ : Int32 = 1,
) -> (@moonvec.NDArray, Array[Double]) raise Refused {
  let n = series.length()
  if lags < 1 || horizon < 1 || n <= lags + horizon - 1 {
    raise Refused::Shape("lag_features: series too short for lags and horizon")
  }
  let rows = n - lags - horizon + 1
  let flat = Array::make(rows * lags, 0.0)
  let targets = Array::make(rows, 0.0)
  for r = 0; r < rows; r = r + 1 {
    for l = 0; l < lags; l = l + 1 {
      flat[r * lags + l] = series[r + l]
    }
    targets[r] = series[r + lags + horizon - 1]
  }
  (from_flat_2d(rows, lags, flat), targets)
}

///|
/// Iteratively roll a one-step regressor forward for `steps` horizons using predicted values as lags.
pub fn forecast_recursive(
  history : ArrayView[Double],
  lags : Int32,
  steps : Int32,
  predict_one : (ArrayView[Double]) -> Double,
) -> Array[Double] raise Refused {
  if history.length() < lags || lags < 1 || steps < 1 {
    raise Refused::Param("forecast_recursive: invalid history, lags, or steps")
  }
  let buf : Array[Double] = []
  let start = history.length() - lags
  for i = start; i < history.length(); i = i + 1 {
    buf.push(history[i])
  }
  let preds : Array[Double] = []
  for _s = 0; _s < steps; _s = _s + 1 {
    let win = buf[buf.length() - lags:buf.length()]
    let yhat = predict_one(win)
    preds.push(yhat)
    buf.push(yhat)
  }
  preds
}

///|
/// Run independent direct multi-step predictors `models[h]` for horizon `h + 1`.
pub fn forecast_direct(
  last_window : ArrayView[Double],
  predictors : Array[(ArrayView[Double]) -> Double],
) -> Array[Double] {
  Array::makei(predictors.length(), h => predictors[h](last_window))
}
