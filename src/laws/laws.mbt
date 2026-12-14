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
