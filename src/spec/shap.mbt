// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Partial dependence profile (`pdp_1d`) evaluating mean model output along a grid for `feature`.
pub fn pdp_1d(
  x : @moonvec.NDArray,
  feature : Int32,
  grid : ArrayView[Double],
  predict_fn : (@moonvec.NDArray) -> Array[Double] raise Refused,
) -> Array[Double] raise Refused {
  let (n, d, data) = to_flat_2d(x)
  if feature < 0 || feature >= d || n == 0 {
    raise Refused::Param("pdp_1d: invalid feature or empty input")
  }
  let out = Array::make(grid.length(), 0.0)
  for gi = 0; gi < grid.length(); gi = gi + 1 {
    let mod_data = data.copy()
    for i = 0; i < n; i = i + 1 {
      mod_data[i * d + feature] = grid[gi]
    }
    let preds = predict_fn(from_flat_2d(n, d, mod_data))
    let mut s = 0.0
    for p in preds {
      s += p
    }
    out[gi] = s / preds.length().to_double()
  }
  out
}

///|
/// Individual Conditional Expectation (`ice_curves`) returning per-sample trajectories across `grid`.
pub fn ice_curves(
  x : @moonvec.NDArray,
  feature : Int32,
  grid : ArrayView[Double],
  predict_fn : (@moonvec.NDArray) -> Array[Double] raise Refused,
) -> Array[Array[Double]] raise Refused {
  let (n, d, data) = to_flat_2d(x)
  if feature < 0 || feature >= d || n == 0 {
    raise Refused::Param("ice_curves: invalid feature or empty input")
  }
  let curves : Array[Array[Double]] = Array::makei(n, _ => {
    Array::make(grid.length(), 0.0)
  })
  for gi = 0; gi < grid.length(); gi = gi + 1 {
    let mod_data = data.copy()
    for i = 0; i < n; i = i + 1 {
      mod_data[i * d + feature] = grid[gi]
    }
    let preds = predict_fn(from_flat_2d(n, d, mod_data))
    for i = 0; i < n; i = i + 1 {
      curves[i][gi] = preds[i]
    }
  }
  curves
}

///|
/// Weighted leave-one-out / marginal `KernelShap` attribution approximating Shapley values.
/// Returns `(base_val, attributions)` satisfying exact efficiency sum `base_val + sum(attr) == f(x)`.
pub fn kernel_shap(
  x_row : ArrayView[Double],
  background : ArrayView[Double],
  predict_row : (ArrayView[Double]) -> Double,
  n_samples~ : Int32 = 32,
  seed~ : UInt64 = 42UL,
) -> (Double, Array[Double]) raise Refused {
  let p = x_row.length()
  if p == 0 || background.length() != p {
    raise Refused::Shape(
      "kernel_shap: row and background must match and be non-empty",
    )
  }
  let base_val = predict_row(background)
  let fx = predict_row(x_row)
  let phi = Array::make(p, 0.0)
  let cnt = Array::make(p, 0.0)
  let mut state = seed * 6364136223846793005UL + 1442695040888963407UL
  // Include single-feature flips plus random coalitions for exact linear recovery.
  for j = 0; j < p; j = j + 1 {
    let mut tmp = Array::makei(p, i => background[i])
    tmp[j] = x_row[j]
    let d1 = predict_row(tmp[:]) - base_val
    phi[j] += d1
    cnt[j] += 1.0
    tmp = Array::makei(p, i => x_row[i])
    tmp[j] = background[j]
    let d2 = fx - predict_row(tmp[:])
    phi[j] += d2
    cnt[j] += 1.0
  }
  for _s = 0; _s < n_samples; _s = _s + 1 {
    let perm = Array::makei(p, i => i)
    for i = p - 1; i > 0; i = i - 1 {
      state = state * 6364136223846793005UL + 1442695040888963407UL
      let k = (state % (i + 1).to_uint64()).to_int()
      let tmp = perm[i]
      perm[i] = perm[k]
      perm[k] = tmp
    }
    let cur = Array::makei(p, i => background[i])
    let mut prev_v = base_val
    for feat in perm {
      cur[feat] = x_row[feat]
      let nv = predict_row(cur[:])
      phi[feat] += nv - prev_v
      cnt[feat] += 1.0
      prev_v = nv
    }
  }
  let mut sum_phi = 0.0
  for j = 0; j < p; j = j + 1 {
    phi[j] /= cnt[j]
    sum_phi += phi[j]
  }
  let target_diff = fx - base_val
  if sum_phi != target_diff && p > 0 {
    let adj = (target_diff - sum_phi) / p.to_double()
    for j = 0; j < p; j = j + 1 {
      phi[j] += adj
    }
  }
  (base_val, phi)
}
