///|
/// Strategy used to choose splits and leaf values in each boosting round.
pub(all) enum BoostStrategy {
  Exact
  Histogram
  SecondOrder
  Symmetric
}

///|
enum BoostTree {
  Cart(@tree.DecisionTreeRegressor)
  SplitTree(BoostNode)
  Oblivious(Array[(Int32, Double)], Array[Double])
}

///|
priv enum BoostNode {
  Leaf(Double)
  Split(Int32, Double, BoostNode, BoostNode)
}

///|
fn eval_boost_node(
  node : BoostNode,
  cols : Int32,
  data : Array[Double],
  row : Int32,
) -> Double {
  match node {
    BoostNode::Leaf(v) => v
    BoostNode::Split(f, t, l, r) =>
      if data[row * cols + f] <= t {
        eval_boost_node(l, cols, data, row)
      } else {
        eval_boost_node(r, cols, data, row)
      }
  }
}

///|
fn eval_oblivious(
  splits : Array[(Int32, Double)],
  leaves : Array[Double],
  cols : Int32,
  data : Array[Double],
  row : Int32,
) -> Double {
  let mut idx = 0
  let base = row * cols
  for d = 0; d < splits.length(); d = d + 1 {
    let (f, thr) = splits[d]
    let bit = if data[base + f] <= thr { 0 } else { 1 }
    idx = (idx << 1) | bit
  }
  leaves[idx]
}

///|
fn build_hist_or_second_order(
  cols : Int32,
  data : Array[Double],
  grad : Array[Double],
  hess : Array[Double],
  idx : Array[Int32],
  depth : Int32,
  max_depth : Int32,
  reg_lambda : Double,
  use_hist : Bool,
  second_order : Bool,
) -> BoostNode {
  let n = idx.length()
  let mut g_sum = 0.0
  let mut h_sum = 0.0
  for i in idx {
    g_sum += grad[i]
    h_sum += hess[i]
  }
  let leaf_val = if second_order {
    -g_sum / (h_sum + reg_lambda)
  } else {
    -g_sum / n.to_double()
  }
  if n < 2 || depth >= max_depth {
    return BoostNode::Leaf(leaf_val)
  }
  let parent_score = if second_order {
    g_sum * g_sum / (h_sum + reg_lambda)
  } else {
    g_sum * g_sum / n.to_double()
  }
  let mut best_gain = 0.0
  let mut best_feat = -1
  let mut best_thr = 0.0
  for j = 0; j < cols; j = j + 1 {
    let mut lo = data[idx[0] * cols + j]
    let mut hi = lo
    for i in idx {
      let v = data[i * cols + j]
      if v < lo {
        lo = v
      }
      if v > hi {
        hi = v
      }
    }
    if hi <= lo + 1.0e-12 {
      continue
    }
    let thresholds : Array[Double] = []
    if use_hist {
      let n_bins = 16
      let step = (hi - lo) / n_bins.to_double()
      for b = 1; b < n_bins; b = b + 1 {
        thresholds.push(lo + b.to_double() * step)
      }
    } else {
      let vals : Array[Double] = []
      for i in idx {
        vals.push(data[i * cols + j])
      }
      vals.sort()
      for k = 0; k < n - 1; k = k + 1 {
        if vals[k + 1] > vals[k] + 1.0e-12 {
          thresholds.push(0.5 * (vals[k] + vals[k + 1]))
        }
      }
    }
    for thr in thresholds {
      let mut gl = 0.0
      let mut hl = 0.0
      let mut cl = 0
      let mut gr = 0.0
      let mut hr = 0.0
      let mut cr = 0
      for i in idx {
        if data[i * cols + j] <= thr {
          gl += grad[i]
          hl += hess[i]
          cl += 1
        } else {
          gr += grad[i]
          hr += hess[i]
          cr += 1
        }
      }
      if cl == 0 || cr == 0 {
        continue
      }
      let score = if second_order {
        gl * gl / (hl + reg_lambda) + gr * gr / (hr + reg_lambda) - parent_score
      } else {
        gl * gl / cl.to_double() + gr * gr / cr.to_double() - parent_score
      }
      if score > best_gain {
        best_gain = score
        best_feat = j
        best_thr = thr
      }
    }
  }
  if best_feat < 0 || best_gain <= 1.0e-12 {
    return BoostNode::Leaf(leaf_val)
  }
  let left_idx : Array[Int32] = []
  let right_idx : Array[Int32] = []
  for i in idx {
    if data[i * cols + best_feat] <= best_thr {
      left_idx.push(i)
    } else {
      right_idx.push(i)
    }
  }
  BoostNode::Split(
    best_feat,
    best_thr,
    build_hist_or_second_order(
      cols,
      data,
      grad,
      hess,
      left_idx,
      depth + 1,
      max_depth,
      reg_lambda,
      use_hist,
      second_order,
    ),
    build_hist_or_second_order(
      cols,
      data,
      grad,
      hess,
      right_idx,
      depth + 1,
      max_depth,
      reg_lambda,
      use_hist,
      second_order,
    ),
  )
}

///|
fn build_symmetric_tree(
  n : Int32,
  cols : Int32,
  data : Array[Double],
  grad : Array[Double],
  max_depth : Int32,
  reg_lambda : Double,
) -> (Array[(Int32, Double)], Array[Double]) {
  let mut bucket_ids = Array::make(n, 0)
  let splits : Array[(Int32, Double)] = []
  for d = 0; d < max_depth; d = d + 1 {
    let n_buckets = 1 << d
    let mut best_score = -1.0
    let mut best_feat = 0
    let mut best_thr = 0.0
    for j = 0; j < cols; j = j + 1 {
      let vals = Array::makei(n, fn(i) { data[i * cols + j] })
      vals.sort()
      for k = 0; k < n - 1; k = k + 1 {
        if vals[k + 1] <= vals[k] + 1.0e-12 {
          continue
        }
        let thr = 0.5 * (vals[k] + vals[k + 1])
        let gl = Array::make(n_buckets, 0.0)
        let cl = Array::make(n_buckets, 0)
        let gr = Array::make(n_buckets, 0.0)
        let cr = Array::make(n_buckets, 0)
        for i = 0; i < n; i = i + 1 {
          let b = bucket_ids[i]
          if data[i * cols + j] <= thr {
            gl[b] += grad[i]
            cl[b] += 1
          } else {
            gr[b] += grad[i]
            cr[b] += 1
          }
        }
        let mut score = 0.0
        for b = 0; b < n_buckets; b = b + 1 {
          if cl[b] > 0 {
            score += gl[b] * gl[b] / (cl[b].to_double() + reg_lambda)
          }
          if cr[b] > 0 {
            score += gr[b] * gr[b] / (cr[b].to_double() + reg_lambda)
          }
        }
        if score > best_score {
          best_score = score
          best_feat = j
          best_thr = thr
        }
      }
    }
    splits.push((best_feat, best_thr))
    let next_ids = Array::make(n, 0)
    for i = 0; i < n; i = i + 1 {
      let bit = if data[i * cols + best_feat] <= best_thr { 0 } else { 1 }
      next_ids[i] = (bucket_ids[i] << 1) | bit
    }
    bucket_ids = next_ids
  }
  let n_leaves = 1 << max_depth
  let g_leaf = Array::make(n_leaves, 0.0)
  let c_leaf = Array::make(n_leaves, 0)
  for i = 0; i < n; i = i + 1 {
    let b = bucket_ids[i]
    g_leaf[b] += grad[i]
    c_leaf[b] += 1
  }
  let leaves = Array::makei(n_leaves, fn(b) {
    if c_leaf[b] == 0 {
      0.0
    } else {
      -g_leaf[b] / (c_leaf[b].to_double() + reg_lambda)
    }
  })
  (splits, leaves)
}

///|
/// Gradient-boosted regression tree ensemble with a configurable boosting strategy and L2 leaf regularisation.
pub struct GBDT {
  n_estimators : Int32
  learning_rate : Double
  max_depth : Int32
  reg_lambda : Double
  strategy : BoostStrategy
  base_score : Double
  trees : Array[BoostTree]
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates an unfitted GBDT with `n_estimators` trees (default `20`), `learning_rate` (default `0.1`), `max_depth` (default `2`), `reg_lambda` (default `1.0`) and `strategy` (default `Exact`).
pub fn GBDT::new(
  n_estimators~ : Int32 = 20,
  learning_rate~ : Double = 0.1,
  max_depth~ : Int32 = 2,
  reg_lambda~ : Double = 1.0,
  strategy~ : BoostStrategy = BoostStrategy::Exact,
) -> GBDT raise @spec.Refused {
  if n_estimators <= 0 || learning_rate <= 0.0 || max_depth <= 0 {
    raise @spec.Refused::Param("invalid GBDT parameters")
  }
  GBDT::{
    n_estimators,
    learning_rate,
    max_depth,
    reg_lambda,
    strategy,
    base_score: 0.0,
    trees: [],
    in_dim: 0,
    fitted: false,
  }
}

///|
pub fn GBDT::fit(
  self : GBDT,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> GBDT raise @spec.Refused {
  let (n, cols, data) = @spec.to_flat_2d(x)
  if n != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  let mut sum = 0.0
  for v in y {
    sum += v
  }
  let base_score = sum / n.to_double()
  let preds = Array::make(n, base_score)
  let trees : Array[BoostTree] = []
  let all_idx = Array::makei(n, fn(i) { i })
  let hess = Array::make(n, 1.0)
  for _m = 0; _m < self.n_estimators; _m = _m + 1 {
    let grad = Array::makei(n, fn(i) { preds[i] - y[i] })
    let tree : BoostTree = match self.strategy {
      BoostStrategy::Exact => {
        let neg_grad = grad.map(fn(g) { -g })
        let dt = @tree.DecisionTreeRegressor::new(max_depth=self.max_depth)
        BoostTree::Cart(dt.fit(x, neg_grad))
      }
      BoostStrategy::Histogram =>
        BoostTree::SplitTree(
          build_hist_or_second_order(
            cols,
            data,
            grad,
            hess,
            all_idx,
            0,
            self.max_depth,
            self.reg_lambda,
            true,
            false,
          ),
        )
      BoostStrategy::SecondOrder =>
        BoostTree::SplitTree(
          build_hist_or_second_order(
            cols,
            data,
            grad,
            hess,
            all_idx,
            0,
            self.max_depth,
            self.reg_lambda,
            false,
            true,
          ),
        )
      BoostStrategy::Symmetric => {
        let (splits, leaves) = build_symmetric_tree(
          n,
          cols,
          data,
          grad,
          self.max_depth,
          self.reg_lambda,
        )
        BoostTree::Oblivious(splits, leaves)
      }
    }
    for i = 0; i < n; i = i + 1 {
      let step = match tree {
        BoostTree::Cart(dt) => dt.predict(x)[i]
        BoostTree::SplitTree(node) => eval_boost_node(node, cols, data, i)
        BoostTree::Oblivious(sp, lv) => eval_oblivious(sp, lv, cols, data, i)
      }
      preds[i] += self.learning_rate * step
    }
    trees.push(tree)
  }
  GBDT::{
    n_estimators: self.n_estimators,
    learning_rate: self.learning_rate,
    max_depth: self.max_depth,
    reg_lambda: self.reg_lambda,
    strategy: self.strategy,
    base_score,
    trees,
    in_dim: cols,
    fitted: true,
  }
}

///|
pub fn GBDT::predict(
  self : GBDT,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("GBDT is not fitted")
  }
  let (n_rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.in_dim {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let out = Array::make(n_rows, self.base_score)
  for tree in self.trees {
    match tree {
      BoostTree::Cart(dt) => {
        let step = dt.predict(x)
        for i = 0; i < n_rows; i = i + 1 {
          out[i] += self.learning_rate * step[i]
        }
      }
      BoostTree::SplitTree(node) =>
        for i = 0; i < n_rows; i = i + 1 {
          out[i] += self.learning_rate * eval_boost_node(node, cols, data, i)
        }
      BoostTree::Oblivious(sp, lv) =>
        for i = 0; i < n_rows; i = i + 1 {
          out[i] += self.learning_rate * eval_oblivious(sp, lv, cols, data, i)
        }
    }
  }
  out
}

///|
pub impl @spec.Regressor for GBDT with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for GBDT with fn predict(self, x) {
  self.predict(x)
}
