// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Incremental Hoeffding decision stump (`River.tree` style) updating class/target stats in O(1).
pub struct HoeffdingStump {
  feature : Int32
  threshold : Double
  mut left_sum : Double
  mut left_cnt : Int32
  mut right_sum : Double
  mut right_cnt : Int32
}

///|
/// Create a `HoeffdingStump` splitting on `feature <= threshold`.
pub fn HoeffdingStump::new(
  feature : Int32,
  threshold : Double,
) -> HoeffdingStump {
  {
    feature,
    threshold,
    left_sum: 0.0,
    left_cnt: 0,
    right_sum: 0.0,
    right_cnt: 0,
  }
}

///|
/// Single-pass online update (`partial_fit`) for one observation `(row, target)`.
pub fn HoeffdingStump::partial_fit(
  self : HoeffdingStump,
  row : ArrayView[Double],
  target : Double,
) -> Unit {
  if row[self.feature] <= self.threshold {
    self.left_sum += target
    self.left_cnt += 1
  } else {
    self.right_sum += target
    self.right_cnt += 1
  }
}

///|
/// Predict running leaf mean for `row`.
pub fn HoeffdingStump::predict_one(
  self : HoeffdingStump,
  row : ArrayView[Double],
) -> Double {
  if row[self.feature] <= self.threshold {
    if self.left_cnt > 0 {
      self.left_sum / self.left_cnt.to_double()
    } else {
      0.0
    }
  } else if self.right_cnt > 0 {
    self.right_sum / self.right_cnt.to_double()
  } else {
    0.0
  }
}

///|
/// Hoeffding bound `sqrt(R^2 * ln(1/delta) / (2n))` governing online split confidence.
pub fn hoeffding_bound(
  range : Double,
  n : Int32,
  delta~ : Double = 0.05,
) -> Double {
  if n <= 0 {
    return 1.0e300
  }
  (range * range * @math.ln(1.0 / delta) / (2.0 * n.to_double())).sqrt()
}
