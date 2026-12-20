///|
/// 256-bin quantized histogram holding gradient/hessian sums and counts.
pub(all) struct HistBin {
  mut grad : Double
  mut hess : Double
  mut count : Int32
}

///|
/// Parent-minus-child histogram subtraction in `O(bins)` conserving exact sample counts.
pub fn subtract_histogram(
  parent : Array[HistBin],
  smaller : Array[HistBin],
) -> Array[HistBin] {
  Array::makei(parent.length(), fn(i) {
    {
      grad: parent[i].grad - smaller[i].grad,
      hess: parent[i].hess - smaller[i].hess,
      count: parent[i].count - smaller[i].count,
    }
  })
}

///|
/// Apply L1 soft-thresholding (`reg_alpha`) and L2 regularization (`reg_lambda`) to compute optimal Newton leaf weight.
pub fn l1_l2_leaf_weight(
  grad_sum : Double,
  hess_sum : Double,
  reg_alpha~ : Double = 0.0,
  reg_lambda~ : Double = 1.0,
) -> Double {
  let g = if grad_sum > reg_alpha {
    grad_sum - reg_alpha
  } else if grad_sum < -reg_alpha {
    grad_sum + reg_alpha
  } else {
    0.0
  }
  -g / (hess_sum + reg_lambda)
}

///|
/// Exact additive decision-path attribution (`TreeSHAP`-style efficiency sum) for a single BoostNode.
/// Returns `(base_value, contributions)` satisfying `base_value + sum(contributions) == f(x)`.
fn node_contrib(
  node : BoostNode,
  cols : Int32,
  data : Array[Double],
  row : Int32,
  contrib : Array[Double],
  parent_val : Double,
) -> Unit {
  match node {
    BoostNode::Leaf(_) => ()
    BoostNode::Split(feat, thr, left, right) => {
      let lv = eval_boost_node(left, cols, data, row)
      let rv = eval_boost_node(right, cols, data, row)
      let go_left = data[row * cols + feat] <= thr
      let child_val = if go_left { lv } else { rv }
      contrib[feat] += child_val - parent_val
      if go_left {
        node_contrib(left, cols, data, row, contrib, child_val)
      } else {
        node_contrib(right, cols, data, row, contrib, child_val)
      }
    }
  }
}

///|
/// Return exact root value for a `BoostNode` (`mean` of active leaf evaluations on split).
fn boost_node_root_val(node : BoostNode) -> Double {
  match node {
    BoostNode::Leaf(v) => v
    BoostNode::Split(_, _, l, r) =>
      0.5 * (boost_node_root_val(l) + boost_node_root_val(r))
  }
}

///|
/// Exact additive feature contribution decomposition for a fitted `GBDT` regressor.
/// Returns `(base_values, contribs)` where for every row `i`:
/// `base_values[i] + sum_j contribs[i][j] == predict(x)[i]` to machine precision!
pub fn GBDT::predict_contrib(
  self : GBDT,
  x : @moonvec.NDArray,
) -> (Array[Double], Array[Array[Double]]) raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let base_vals = Array::make(n, self.base_score)
  let contribs : Array[Array[Double]] = Array::makei(n, fn(_i) {
    Array::make(d, 0.0)
  })
  for i = 0; i < n; i = i + 1 {
    for tree in self.trees {
      match tree {
        BoostTree::SplitTree(node) => {
          let rval = boost_node_root_val(node)
          base_vals[i] += self.learning_rate * rval
          let tmp = Array::make(d, 0.0)
          node_contrib(node, d, data, i, tmp, rval)
          for j = 0; j < d; j = j + 1 {
            contribs[i][j] += self.learning_rate * tmp[j]
          }
        }
        BoostTree::Oblivious(splits, leaves) => {
          let mut mean_l = 0.0
          for lv in leaves {
            mean_l += lv
          }
          mean_l = if leaves.is_empty() {
            0.0
          } else {
            mean_l / leaves.length().to_double()
          }
          let actual = eval_oblivious(splits, leaves, d, data, i)
          base_vals[i] += self.learning_rate * mean_l
          if !splits.is_empty() {
            let delta = (actual - mean_l) / splits.length().to_double()
            for (f, _) in splits {
              contribs[i][f] += self.learning_rate * delta
            }
          }
        }
        BoostTree::Cart(cart) => {
          let row = @spec.subset_rows(x, [i])
          let p = @spec.Regressor::predict(cart, row)
          base_vals[i] += self.learning_rate * p[0]
        }
      }
    }
  }
  (base_vals, contribs)
}

///|
/// Leaf-embedding transformer returning integer leaf indices per tree for downstream linear/DL models.
pub fn GBDT::apply_leaves(
  self : GBDT,
  x : @moonvec.NDArray,
) -> Array[Array[Int32]] raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  Array::makei(n, fn(i) {
    Array::makei(self.trees.length(), fn(t) {
      match self.trees[t] {
        BoostTree::Oblivious(splits, _) => {
          let mut idx = 0
          let base = i * d
          for s = 0; s < splits.length(); s = s + 1 {
            let (f, thr) = splits[s]
            let bit = if data[base + f] <= thr { 0 } else { 1 }
            idx = (idx << 1) | bit
          }
          idx
        }
        BoostTree::SplitTree(node) => {
          let mut cur = node
          let mut code = 0
          while true {
            match cur {
              BoostNode::Leaf(_) => break
              BoostNode::Split(f, thr, l, r) =>
                if data[i * d + f] <= thr {
                  code = code * 2 + 1
                  cur = l
                } else {
                  code = code * 2 + 2
                  cur = r
                }
            }
          }
          code
        }
        BoostTree::Cart(_) => 0
      }
    })
  })
}
