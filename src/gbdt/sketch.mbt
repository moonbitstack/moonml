// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Hessian-weighted quantile sketch (`XGBoost` `WeightedSketch`) producing candidate split thresholds.
pub fn weighted_sketch(
  values : ArrayView[Double],
  hessians : ArrayView[Double],
  max_bins~ : Int32 = 8,
) -> Array[Double] raise @spec.Refused {
  let n = values.length()
  if n == 0 || hessians.length() != n || max_bins < 1 {
    raise @spec.Refused::Param("weighted_sketch: invalid inputs")
  }
  let pairs : Array[(Double, Double)] = Array::makei(n, i => {
    let h = if hessians[i] > 0.0 { hessians[i] } else { 0.0 }
    (values[i], h)
  })
  pairs.sort_by((a, b) => a.0.compare(b.0))
  let mut tot_h = 0.0
  for p in pairs {
    tot_h += p.1
  }
  if tot_h <= 1.0e-15 {
    return [pairs[n / 2].0]
  }
  let step = tot_h / max_bins.to_double()
  let cuts : Array[Double] = []
  let mut acc = 0.0
  let mut next_target = step
  for i = 0; i < n - 1; i = i + 1 {
    acc += pairs[i].1
    if acc >= next_target && pairs[i + 1].0 > pairs[i].0 {
      cuts.push(0.5 * (pairs[i].0 + pairs[i + 1].0))
      next_target += step
    }
  }
  if cuts.is_empty() {
    cuts.push(pairs[n / 2].0)
  }
  cuts
}

///|
/// Enforce a monotone constraint (`+1` non-decreasing, `-1` non-increasing, `0` free) on a leaf pair.
pub fn enforce_monotone_pair(
  left_val : Double,
  right_val : Double,
  mono : Int32,
) -> (Double, Double) {
  if mono > 0 && left_val > right_val {
    let mid = 0.5 * (left_val + right_val)
    (mid, mid)
  } else if mono < 0 && left_val < right_val {
    let mid = 0.5 * (left_val + right_val)
    (mid, mid)
  } else {
    (left_val, right_val)
  }
}

///|
/// Monotone-constrained single-feature decision stump (`+1` increasing / `-1` decreasing).
pub struct MonotoneStump {
  feature : Int32
  threshold : Double
  left_val : Double
  right_val : Double
  mono : Int32
}

///|
/// Fit a monotone-constrained Newton stump minimizing L2 residual subject to `mono` direction.
pub fn MonotoneStump::fit(
  x : @moonvec.NDArray,
  grads : ArrayView[Double],
  hess : ArrayView[Double],
  feature~ : Int32,
  mono~ : Int32 = 1,
  reg_lambda~ : Double = 1.0,
) -> MonotoneStump raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if feature < 0 || feature >= d || grads.length() != n || hess.length() != n {
    raise @spec.Refused::Param("MonotoneStump::fit: invalid shapes")
  }
  let col = Array::makei(n, i => data[i * d + feature])
  let cuts = weighted_sketch(col[:], hess, max_bins=12)
  let mut best_thr = cuts[0]
  let mut best_l = 0.0
  let mut best_r = 0.0
  let mut best_gain = -1.0e300
  for thr in cuts {
    let mut gl = 0.0
    let mut hl = 0.0
    let mut gr = 0.0
    let mut hr = 0.0
    for i = 0; i < n; i = i + 1 {
      if data[i * d + feature] <= thr {
        gl += grads[i]
        hl += hess[i]
      } else {
        gr += grads[i]
        hr += hess[i]
      }
    }
    let raw_l = -gl / (hl + reg_lambda)
    let raw_r = -gr / (hr + reg_lambda)
    let (wl, wr) = enforce_monotone_pair(raw_l, raw_r, mono)
    let gain = -(gl * wl +
      0.5 * (hl + reg_lambda) * wl * wl +
      gr * wr +
      0.5 * (hr + reg_lambda) * wr * wr)
    if gain > best_gain {
      best_gain = gain
      best_thr = thr
      best_l = wl
      best_r = wr
    }
  }
  { feature, threshold: best_thr, left_val: best_l, right_val: best_r, mono, }
}

///|
/// Predict values across 2D matrix `x`.
pub fn MonotoneStump::predict(
  self : MonotoneStump,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  Array::makei(n, i => {
    if data[i * d + self.feature] <= self.threshold {
      self.left_val
    } else {
      self.right_val
    }
  })
}

///|
/// DART dropout weight mask selecting which previous boosting trees are dropped in a round.
pub fn dart_drop_indices(
  n_trees : Int32,
  drop_rate~ : Double = 0.1,
  seed~ : UInt64 = 42UL,
) -> Array[Bool] {
  let mut s = seed * 6364136223846793005UL + 1442695040888963407UL
  Array::makei(n_trees, _ => {
    s = s * 6364136223846793005UL + 1442695040888963407UL
    let u = ((s >> 11) & 0x1FFFFFUL).to_double() / 2097152.0
    u < drop_rate
  })
}
