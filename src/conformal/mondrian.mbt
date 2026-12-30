///|
/// Mondrian group-conditional conformal regressor guaranteeing `>= 1 - alpha` coverage per group.
pub struct MondrianReg {
  alpha : Double
  group_q : Map[Int32, Double]
  global_q : Double
}

///|
/// Create a `MondrianReg` calibrator targeting miscoverage `alpha` within every group.
pub fn MondrianReg::new(
  alpha~ : Double = 0.1,
) -> MondrianReg raise @spec.Refused {
  if alpha <= 0.0 || alpha >= 1.0 {
    raise @spec.Refused::Param("MondrianReg alpha must be in (0, 1)")
  }
  { alpha, group_q: Map([]), global_q: 0.0, }
}

///|
fn conformal_quantile(scores : Array[Double], alpha : Double) -> Double {
  let n = scores.length()
  if n == 0 {
    return 0.0
  }
  scores.sort()
  let raw_rank = ((n + 1).to_double() * (1.0 - alpha)).ceil().to_int()
  let idx = if raw_rank < 1 {
    0
  } else if raw_rank > n {
    n - 1
  } else {
    raw_rank - 1
  }
  scores[idx]
}

///|
/// Calibrate per-group absolute residual quantiles from held-out calibration points.
pub fn MondrianReg::calibrate(
  self : MondrianReg,
  y_cal : ArrayView[Double],
  y_pred_cal : ArrayView[Double],
  groups_cal : ArrayView[Int32],
) -> MondrianReg raise @spec.Refused {
  let n = y_cal.length()
  if n == 0 || y_pred_cal.length() != n || groups_cal.length() != n {
    raise @spec.Refused::Shape("MondrianReg calibration arrays must match")
  }
  let all_scores : Array[Double] = []
  let by_group : Map[Int32, Array[Double]] = Map([])
  for i = 0; i < n; i = i + 1 {
    let s = (y_cal[i] - y_pred_cal[i]).abs()
    all_scores.push(s)
    let g = groups_cal[i]
    match by_group.get(g) {
      Some(arr) => arr.push(s)
      None => by_group[g] = [s]
    }
  }
  let global_q = conformal_quantile(all_scores, self.alpha)
  let group_q : Map[Int32, Double] = Map([])
  for g, arr in by_group {
    group_q[g] = conformal_quantile(arr, self.alpha)
  }
  { alpha: self.alpha, group_q, global_q, }
}

///|
/// Predict group-conditional `(lower, upper)` intervals for test forecasts.
pub fn MondrianReg::predict_interval(
  self : MondrianReg,
  y_pred : ArrayView[Double],
  groups : ArrayView[Int32],
) -> Array[(Double, Double)] {
  Array::makei(y_pred.length(), fn(i) {
    let q = self.group_q.get(groups[i]).unwrap_or(self.global_q)
    (y_pred[i] - q, y_pred[i] + q)
  })
}

///|
/// Mondrian group-conditional conformal classifier using LAC nonconformity scores `1 - p_y`.
pub struct MondrianClf {
  alpha : Double
  group_q : Map[Int32, Double]
  global_q : Double
}

///|
/// Create a `MondrianClf` calibrator targeting miscoverage `alpha` within every group.
pub fn MondrianClf::new(
  alpha~ : Double = 0.1,
) -> MondrianClf raise @spec.Refused {
  if alpha <= 0.0 || alpha >= 1.0 {
    raise @spec.Refused::Param("MondrianClf alpha must be in (0, 1)")
  }
  { alpha, group_q: Map([]), global_q: 1.0, }
}

///|
/// Calibrate per-group LAC score quantiles on held-out probabilities and labels.
pub fn MondrianClf::calibrate(
  self : MondrianClf,
  cal_probs : Array[Array[Double]],
  cal_labels : ArrayView[Int32],
  groups_cal : ArrayView[Int32],
) -> MondrianClf raise @spec.Refused {
  let n = cal_probs.length()
  if n == 0 || cal_labels.length() != n || groups_cal.length() != n {
    raise @spec.Refused::Shape("MondrianClf calibration arrays must match")
  }
  let all_scores : Array[Double] = []
  let by_group : Map[Int32, Array[Double]] = Map([])
  for i = 0; i < n; i = i + 1 {
    let s = 1.0 - cal_probs[i][cal_labels[i]]
    all_scores.push(s)
    let g = groups_cal[i]
    match by_group.get(g) {
      Some(arr) => arr.push(s)
      None => by_group[g] = [s]
    }
  }
  let global_q = conformal_quantile(all_scores, self.alpha)
  let group_q : Map[Int32, Double] = Map([])
  for g, arr in by_group {
    group_q[g] = conformal_quantile(arr, self.alpha)
  }
  { alpha: self.alpha, group_q, global_q, }
}

///|
/// Predict label sets with group-conditional finite-sample coverage guarantee.
pub fn MondrianClf::predict_set(
  self : MondrianClf,
  probs : ArrayView[Double],
  group : Int32,
) -> Array[Int32] {
  let q = self.group_q.get(group).unwrap_or(self.global_q)
  lac_predict_sets(probs, q)
}
