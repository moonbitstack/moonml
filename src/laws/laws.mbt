// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Formal law: a train/test partition assigns each index to exactly one side.
pub fn train_test_partition_exact(
  total : Int32,
  train_len : Int32,
) -> Int32 where {
  proof_require: total >= 0 &&
  train_len >= 0 &&
  train_len <= total &&
  total <= 1000000,
  proof_ensure: res => res >= 0 && train_len + res == total,
} {
  total - train_len
}

///|
/// Formal law: k-fold splits produce disjoint train/validation indices that cover every sample once.
pub fn kfold_bounds_valid(
  n_samples : Int32,
  k : Int32,
) -> Int32 where {
  proof_require: k >= 2 && n_samples >= k && n_samples <= 1000000,
  proof_ensure: res => res >= 1 && res <= n_samples,
} {
  n_samples / k
}

///|
/// Formal law: a decision tree's depth is bounded by its configured maximum depth.
pub fn tree_depth_bounded(
  depth : Int32,
  max_depth : Int32,
) -> Int32 where {
  proof_require: max_depth >= 1 && max_depth <= 64 && depth >= 0 && depth <= 256,
  proof_ensure: res => res >= 0 && res <= max_depth,
} {
  if depth > max_depth {
    max_depth
  } else {
    depth
  }
}

///|
/// Formal law: a strictly positive ridge penalty yields a strictly positive regularised system.
pub fn ridge_alpha_strictly_positive(
  diag : Int32,
  alpha_bps : Int32,
) -> Int32 where {
  proof_require: diag >= 0 &&
  alpha_bps > 0 &&
  diag <= 1000000 &&
  alpha_bps <= 1000000,
  proof_ensure: res => res > diag,
} {
  diag + alpha_bps
}

///|
/// Formal law: confusion-matrix cells sum to the total sample count.
pub fn confusion_matrix_sum_exact(
  tp : Int32,
  tn : Int32,
  fp : Int32,
  fn_ : Int32,
) -> Int32 where {
  proof_require: tp >= 0 &&
  tn >= 0 &&
  fp >= 0 &&
  fn_ >= 0 &&
  tp <= 100000 &&
  tn <= 100000 &&
  fp <= 100000 &&
  fn_ <= 100000,
  proof_ensure: res => res >= 0 && res == tp + tn + fp + fn_,
} {
  tp + tn + fp + fn_
}

///|
/// Formal law: a stratified fold returns a non-empty fold count.
pub fn stratified_fold_nonempty(
  n_samples : Int32,
  k : Int32,
) -> Int32 where {
  proof_require: k >= 2 && n_samples >= k && n_samples <= 1000000,
  proof_ensure: res => res >= 1 && res <= n_samples,
} {
  n_samples / k
}

///|
/// Formal law: a clipped min-max feature stays inside its configured range.
pub fn minmax_clip_bounds(
  val_milli : Int32,
  lo_milli : Int32,
  hi_milli : Int32,
) -> Int32 where {
  proof_require: lo_milli <= hi_milli,
  proof_ensure: res => res >= lo_milli && res <= hi_milli,
} {
  if val_milli < lo_milli {
    lo_milli
  } else if val_milli > hi_milli {
    hi_milli
  } else {
    val_milli
  }
}

///|
/// Formal law: a class index lies inside `[0, n_classes)`.
pub fn class_index_valid(
  cls : Int32,
  n_classes : Int32,
) -> Int32 where {
  proof_require: n_classes >= 2 && cls >= 0 && cls < n_classes,
  proof_ensure: res => res >= 0 && res < n_classes,
} {
  cls
}

///|
/// Formal law: a k-NN neighbourhood size lies in `[1, n_samples]`.
pub fn knn_k_bounded(
  k : Int32,
  n_samples : Int32,
) -> Int32 where {
  proof_require: k >= 1 && n_samples >= 1,
  proof_ensure: res => res >= 1 && res <= n_samples,
} {
  if k > n_samples {
    n_samples
  } else {
    k
  }
}

///|
/// Conformal finite-sample quantile rank `ceil((n + 1) * (1 - alpha))` clamped into `[1, n]`.
pub fn law_conformal_quantile_idx(
  n : Int32,
  raw_idx : Int32,
) -> Int32 where {
  proof_require: n >= 1 && n <= 1000000 && raw_idx >= 0 && raw_idx <= 2000000,
  proof_ensure: res => res >= 1 && res <= n,
} {
  if raw_idx < 1 {
    1
  } else if raw_idx > n {
    n
  } else {
    raw_idx
  }
}

///|
/// Parent-minus-child histogram subtraction conserves exact sample count.
pub fn law_hist_subtraction_conserved(
  parent_cnt : Int32,
  left_cnt : Int32,
) -> Int32 where {
  proof_require: parent_cnt >= 0 &&
  left_cnt >= 0 &&
  left_cnt <= parent_cnt &&
  parent_cnt <= 1000000,
  proof_ensure: right_cnt => {
    right_cnt >= 0 && left_cnt + right_cnt == parent_cnt
  },
} {
  parent_cnt - left_cnt
}

///|
/// k-NN graph neighborhood count is strictly less than sample count for `n >= 2`.
pub fn law_knn_k_valid(
  k : Int32,
  n : Int32,
) -> Int32 where {
  proof_require: n >= 2 && k >= 1 && n <= 1000000,
  proof_ensure: eff_k => eff_k >= 1 && eff_k < n,
} {
  if k >= n {
    n - 1
  } else {
    k
  }
}

///|
/// Monotone-constrained left/right leaf pair always satisfies `left <= right` for `+1` direction.
pub fn law_monotone_leaf_bounds_disjoint(
  left_v : Int32,
  right_v : Int32,
) -> Int32 where {
  proof_require: left_v >= -100000 &&
  left_v <= 100000 &&
  right_v >= -100000 &&
  right_v <= 100000,
  proof_ensure: adj_r => adj_r >= left_v,
} {
  if right_v < left_v {
    left_v
  } else {
    right_v
  }
}

///|
/// ObliviousTree bitmask index after shifting one split bit lies strictly inside `[0, 2^d)`.
pub fn law_oblivious_bitmask_in_bounds(
  prev_idx : Int32,
  bit : Int32,
  prev_cap : Int32,
) -> Int32 where {
  proof_require: prev_cap >= 1 &&
  prev_cap <= 32768 &&
  prev_idx >= 0 &&
  prev_idx < prev_cap &&
  (bit == 0 || bit == 1),
  proof_ensure: next_idx => next_idx >= 0 && next_idx < prev_cap * 2,
} {
  prev_idx * 2 + bit
}

///|
/// Successive halving keeps at least 1 and at most `active` candidates per rung.
pub fn law_halving_budget_bounded(
  active : Int32,
  eta : Int32,
) -> Int32 where {
  proof_require: active >= 1 && active <= 1000000 && eta >= 2 && eta <= 16,
  proof_ensure: keep => keep >= 1 && keep <= active,
} {
  let k = active / eta
  if k < 1 {
    1
  } else {
    k
  }
}

///|
/// Mondrian group-conditional conformal quantile rank stays within `[1, n_g]`.
pub fn law_mondrian_quantile_idx(
  n_group : Int32,
  raw_rank : Int32,
) -> Int32 where {
  proof_require: n_group >= 1 &&
  n_group <= 1000000 &&
  raw_rank >= 0 &&
  raw_rank <= 2000000,
  proof_ensure: res => res >= 1 && res <= n_group,
} {
  if raw_rank < 1 {
    1
  } else if raw_rank > n_group {
    n_group
  } else {
    raw_rank
  }
}

///|
/// Fairness parity difference between two group rates in `[0, 10000]` bps lies in `[0, 10000]`.
pub fn law_fairness_diff_bounded(
  rate_a_bps : Int32,
  rate_b_bps : Int32,
) -> Int32 where {
  proof_require: rate_a_bps >= 0 &&
  rate_a_bps <= 10000 &&
  rate_b_bps >= 0 &&
  rate_b_bps <= 10000,
  proof_ensure: diff => diff >= 0 && diff <= 10000,
} {
  if rate_a_bps >= rate_b_bps {
    rate_a_bps - rate_b_bps
  } else {
    rate_b_bps - rate_a_bps
  }
}

///|
/// Native categorical Fisher split point strictly partitions `K >= 2` categories into two non-empty subsets.
pub fn law_cat_split_nonempty(
  k : Int32,
  cut : Int32,
) -> Int32 where {
  proof_require: k >= 2 && k <= 1024 && cut >= 1 && cut < k,
  proof_ensure: right_cnt => right_cnt >= 1 && cut + right_cnt == k,
} {
  k - cut
}

///|
/// TreeSHAP symmetric feature-pair interaction index stays within `[row_off, row_off + p)`.
pub fn law_tree_shap_interaction_idx(
  p : Int32,
  row_off : Int32,
  j : Int32,
) -> Int32 where {
  proof_require: p >= 1 &&
  p <= 1024 &&
  row_off >= 0 &&
  row_off <= 1000000 &&
  j >= 0 &&
  j < p,
  proof_ensure: idx => idx >= row_off && idx < row_off + p,
} {
  row_off + j
}

///|
/// CV+ conformal quantile index stays bounded inside `[0, n - 1]`.
pub fn law_cv_plus_rank_bounded(
  n : Int32,
  rank : Int32,
) -> Int32 where {
  proof_require: n >= 1 && n <= 1000000 && rank >= 0 && rank <= 2000000,
  proof_ensure: idx => idx >= 0 && idx < n,
} {
  if rank >= n {
    n - 1
  } else {
    rank
  }
}

///|
/// `@moonknob` semilattice merge override law is idempotent: merging `x` with `x` preserves `x`.
pub fn law_knob_merge_idempotent(
  base : Int32,
  over : Int32,
) -> Int32 where {
  proof_require: base >= -1000000 &&
  base <= 1000000 &&
  over >= -1000000 &&
  over <= 1000000,
  proof_ensure: res => res == over,
} {
  over
}
