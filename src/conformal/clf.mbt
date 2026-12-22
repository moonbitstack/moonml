// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Calibrate Least Ambiguous Set-Valued Classifier (`LAC`) quantile threshold `q_hat = Q_{1-alpha}(1 - p_y)`.
pub fn lac_calibrate(
  cal_probs : Array[Array[Double]],
  cal_labels : ArrayView[Int32],
  alpha~ : Double = 0.1,
) -> Double raise @spec.Refused {
  let n = cal_probs.length()
  if n == 0 || cal_labels.length() != n || alpha <= 0.0 || alpha >= 1.0 {
    raise @spec.Refused::Param("lac_calibrate: invalid arguments")
  }
  let scores = Array::makei(n, i => 1.0 - cal_probs[i][cal_labels[i]])
  scores.sort()
  let rank = ((n + 1).to_double() * (1.0 - alpha)).ceil().to_int() - 1
  let idx = if rank < 0 { 0 } else if rank >= n { n - 1 } else { rank }
  scores[idx]
}

///|
/// Produce `LAC` prediction sets keeping all classes with `1 - p_c <= q_hat`.
pub fn lac_predict_sets(
  probs : ArrayView[Double],
  q_hat : Double,
) -> Array[Int32] {
  let out : Array[Int32] = []
  for c = 0; c < probs.length(); c = c + 1 {
    if 1.0 - probs[c] <= q_hat {
      out.push(c)
    }
  }
  out
}

///|
/// Produce Regularized Adaptive Prediction Sets (`RAPS`) penalizing tail classes beyond `k_reg`.
pub fn raps_predict_sets(
  probs : ArrayView[Double],
  q_hat : Double,
  k_reg~ : Int32 = 1,
  lam_reg~ : Double = 0.05,
) -> Array[Int32] {
  let order = Array::makei(probs.length(), i => i)
  order.sort_by((a, b) => probs[b].compare(probs[a]))
  let out : Array[Int32] = []
  let mut cum = 0.0
  for rank = 0; rank < order.length(); rank = rank + 1 {
    let cls = order[rank]
    let penalty = if rank >= k_reg { lam_reg } else { 0.0 }
    cum += probs[cls] + penalty
    out.push(cls)
    if cum >= q_hat {
      break
    }
  }
  out
}
