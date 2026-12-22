// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Direct uplift tree stump splitting to maximize squared treatment-control effect divergence.
pub struct UpliftTree {
  feature : Int32
  threshold : Double
  left_uplift : Double
  right_uplift : Double
}

///|
/// Fit an `UpliftTree` maximizing `|tau_left - tau_right|` across features.
pub fn UpliftTree::fit(
  x : @moonvec.NDArray,
  treatment : ArrayView[Int32],
  outcome : ArrayView[Double],
) -> UpliftTree raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n == 0 || treatment.length() != n || outcome.length() != n {
    raise @spec.Refused::Shape("UpliftTree::fit: mismatched shapes")
  }
  let mut best_f = 0
  let mut best_thr = 0.0
  let mut best_ul = 0.0
  let mut best_ur = 0.0
  let mut best_score = -1.0
  for f = 0; f < d; f = f + 1 {
    let col = Array::makei(n, i => data[i * d + f])
    col.sort()
    let thr = if n >= 2 { 0.5 * (col[n / 2 - 1] + col[n / 2]) } else { col[0] }
    let mut lt1 = 0.0
    let mut lt0 = 0.0
    let mut ly1 = 0.0
    let mut ly0 = 0.0
    let mut rt1 = 0.0
    let mut rt0 = 0.0
    let mut ry1 = 0.0
    let mut ry0 = 0.0
    for i = 0; i < n; i = i + 1 {
      let is_t = treatment[i] == 1
      if data[i * d + f] <= thr {
        if is_t {
          lt1 += 1.0
          ly1 += outcome[i]
        } else {
          lt0 += 1.0
          ly0 += outcome[i]
        }
      } else if is_t {
        rt1 += 1.0
        ry1 += outcome[i]
      } else {
        rt0 += 1.0
        ry0 += outcome[i]
      }
    }
    let ul = (if lt1 > 0.0 { ly1 / lt1 } else { 0.0 }) -
      (if lt0 > 0.0 { ly0 / lt0 } else { 0.0 })
    let ur = (if rt1 > 0.0 { ry1 / rt1 } else { 0.0 }) -
      (if rt0 > 0.0 { ry0 / rt0 } else { 0.0 })
    let sc = (ul - ur).abs()
    if sc > best_score {
      best_score = sc
      best_f = f
      best_thr = thr
      best_ul = ul
      best_ur = ur
    }
  }
  {
    feature: best_f,
    threshold: best_thr,
    left_uplift: best_ul,
    right_uplift: best_ur,
  }
}

///|
/// Predict individual conditional uplift score for each row of `x`.
pub fn UpliftTree::predict(
  self : UpliftTree,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  Array::makei(n, i => {
    if data[i * d + self.feature] <= self.threshold {
      self.left_uplift
    } else {
      self.right_uplift
    }
  })
}

///|
/// Cumulative Qini curve ordered by descending predicted uplift.
pub fn qini_curve(
  uplift_scores : ArrayView[Double],
  treatment : ArrayView[Int32],
  outcome : ArrayView[Double],
) -> Array[Double] raise @spec.Refused {
  let n = uplift_scores.length()
  if n == 0 || treatment.length() != n || outcome.length() != n {
    raise @spec.Refused::Shape("qini_curve: mismatched inputs")
  }
  let order = Array::makei(n, i => i)
  order.sort_by((a, b) => uplift_scores[b].compare(uplift_scores[a]))
  let mut yt = 0.0
  let mut yc = 0.0
  let mut nt = 0.0
  let mut nc = 0.0
  let curve : Array[Double] = []
  for idx in order {
    if treatment[idx] == 1 {
      yt += outcome[idx]
      nt += 1.0
    } else {
      yc += outcome[idx]
      nc += 1.0
    }
    let ratio = if nc > 0.0 { nt / nc } else { 0.0 }
    curve.push(yt - yc * ratio)
  }
  curve
}

///|
/// Area Under the Uplift Curve (`auuc_score`) via trapezoidal integration of the normalized Qini curve.
pub fn auuc_score(
  uplift_scores : ArrayView[Double],
  treatment : ArrayView[Int32],
  outcome : ArrayView[Double],
) -> Double raise @spec.Refused {
  let c = qini_curve(uplift_scores, treatment, outcome)
  let mut s = 0.0
  for v in c {
    s += v
  }
  s / c.length().to_double()
}
