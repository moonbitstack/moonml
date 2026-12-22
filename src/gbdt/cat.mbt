// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Symmetric balanced `ObliviousTree` (`CatBoost` style) with O(depth) branchless bitmask leaf lookup.
pub struct ObliviousTree {
  features : Array[Int32]
  thresholds : Array[Double]
  leaves : Array[Double]
}

///|
/// Construct an `ObliviousTree` verifying `leaves.length() == 1 << depth`.
pub fn ObliviousTree::new(
  features : Array[Int32],
  thresholds : Array[Double],
  leaves : Array[Double],
) -> ObliviousTree raise @spec.Refused {
  let d = features.length()
  if d != thresholds.length() || d > 16 {
    raise @spec.Refused::Param(
      "ObliviousTree: invalid depth or mismatched thresholds",
    )
  }
  let expected = 1 << d
  if leaves.length() != expected {
    raise @spec.Refused::Shape(
      "ObliviousTree: leaves length must equal 2^depth",
    )
  }
  { features, thresholds, leaves, }
}

///|
/// Evaluate a single sample row in `O(depth)` using bitmask indexing.
pub fn ObliviousTree::predict_row(
  self : ObliviousTree,
  row : ArrayView[Double],
) -> Double {
  let mut idx = 0
  for level = 0; level < self.features.length(); level = level + 1 {
    let f = self.features[level]
    let bit = if row[f] > self.thresholds[level] { 1 } else { 0 }
    idx = (idx << 1) | bit
  }
  self.leaves[idx]
}

///|
/// Evaluate every row of 2D matrix `x` via bitmask lookup.
pub fn ObliviousTree::predict(
  self : ObliviousTree,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  Array::makei(n, i => {
    let mut idx = 0
    for level = 0; level < self.features.length(); level = level + 1 {
      let f = self.features[level]
      let bit = if data[i * d + f] > self.thresholds[level] { 1 } else { 0 }
      idx = (idx << 1) | bit
    }
    self.leaves[idx]
  })
}

///|
/// Fit an `ObliviousTree` of given `depth` by greedily selecting the best symmetric split per level.
pub fn ObliviousTree::fit(
  x : @moonvec.NDArray,
  y : ArrayView[Double],
  depth~ : Int32 = 3,
  reg_lambda~ : Double = 1.0,
) -> ObliviousTree raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n == 0 || y.length() != n || depth < 1 || depth > 8 {
    raise @spec.Refused::Param("ObliviousTree::fit: invalid arguments")
  }
  let features : Array[Int32] = []
  let thresholds : Array[Double] = []
  let leaf_assign = Array::make(n, 0)
  for level = 0; level < depth; level = level + 1 {
    let n_leaves = 1 << level
    let mut best_f = 0
    let mut best_thr = 0.0
    let mut best_score = -1.0e300
    for f = 0; f < d; f = f + 1 {
      let mut min_v = data[f]
      let mut max_v = data[f]
      for i = 1; i < n; i = i + 1 {
        let v = data[i * d + f]
        if v < min_v {
          min_v = v
        }
        if v > max_v {
          max_v = v
        }
      }
      if max_v <= min_v {
        continue
      }
      let mid = 0.5 * (min_v + max_v)
      let sums = Array::make(n_leaves * 2, 0.0)
      let cnts = Array::make(n_leaves * 2, 0.0)
      for i = 0; i < n; i = i + 1 {
        let bit = if data[i * d + f] > mid { 1 } else { 0 }
        let b = (leaf_assign[i] << 1) | bit
        sums[b] += y[i]
        cnts[b] += 1.0
      }
      let mut score = 0.0
      for b = 0; b < n_leaves * 2; b = b + 1 {
        score += sums[b] * sums[b] / (cnts[b] + reg_lambda)
      }
      if score > best_score {
        best_score = score
        best_f = f
        best_thr = mid
      }
    }
    features.push(best_f)
    thresholds.push(best_thr)
    for i = 0; i < n; i = i + 1 {
      let bit = if data[i * d + best_f] > best_thr { 1 } else { 0 }
      leaf_assign[i] = (leaf_assign[i] << 1) | bit
    }
  }
  let n_final = 1 << depth
  let sums = Array::make(n_final, 0.0)
  let cnts = Array::make(n_final, 0.0)
  for i = 0; i < n; i = i + 1 {
    sums[leaf_assign[i]] += y[i]
    cnts[leaf_assign[i]] += 1.0
  }
  let leaves = Array::makei(n_final, b => sums[b] / (cnts[b] + reg_lambda))
  { features, thresholds, leaves, }
}
