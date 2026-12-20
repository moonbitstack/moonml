// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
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
