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
/// Exclusive Feature Bundle produced by greedy coloring over the sparse conflict graph.
pub(all) struct EfbBundle {
  features : Array[Int32]
  offsets : Array[Double]
}

///|
/// Group mutually exclusive sparse features via `@moongraph/color.greedy_coloring`
/// so histogram building merges non-conflicting columns into disjoint ranges.
pub fn efb_bundle_features(
  x : @moonvec.NDArray,
  max_conflict_rate~ : Double = 0.0,
) -> Array[EfbBundle] raise @spec.Refused {
  if max_conflict_rate < 0.0 || max_conflict_rate > 1.0 {
    raise @spec.Refused::Param("max_conflict_rate must lie in [0, 1]")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  if d == 0 {
    return []
  }
  let g : @moongraph.Graph[Int32, Unit] = @moongraph.Graph::new(directed=false)
  for j = 0; j < d; j = j + 1 {
    let _ = g.add_node(j)
  }
  if n > 0 {
    let denom = n.to_double()
    for a = 0; a < d; a = a + 1 {
      for b = a + 1; b < d; b = b + 1 {
        let mut conflicts = 0
        for i = 0; i < n; i = i + 1 {
          let va = data[i * d + a]
          let vb = data[i * d + b]
          if va != 0.0 && vb != 0.0 {
            conflicts += 1
          }
        }
        if conflicts.to_double() / denom > max_conflict_rate {
          let _ = g.add_edge(a, b, ())
        }
      }
    }
  }
  let coloring = @color.greedy_coloring(
    g,
    order=@color.ColoringOrder::LargestFirst,
  )
  let groups : Array[Array[Int32]] = Array::makei(coloring.count, fn(_) { [] })
  for j = 0; j < d; j = j + 1 {
    groups[coloring.color[j]].push(j)
  }
  let bundles : Array[EfbBundle] = []
  for grp in groups {
    let offsets : Array[Double] = []
    let mut cur = 0.0
    for f in grp {
      offsets.push(cur)
      let mut max_v = 0.0
      for i = 0; i < n; i = i + 1 {
        let v = data[i * d + f].abs()
        if v > max_v {
          max_v = v
        }
      }
      cur += max_v + 1.0
    }
    bundles.push({ features: grp, offsets, })
  }
  bundles
}

///|
/// Native categorical Fisher optimal split: orders category bins by `grad / (hess + reg_lambda)`
/// and scans `K - 1` contiguous partitions in `O(K log K)`.
pub fn fisher_cat_split(
  cat_grads : ArrayView[Double],
  cat_hess : ArrayView[Double],
  reg_lambda~ : Double = 1.0,
) -> (Array[Int32], Double) {
  let k = cat_grads.length()
  if k < 2 || cat_hess.length() != k {
    return ([], 0.0)
  }
  let order = Array::makei(k, fn(i) { i })
  order.sort_by(fn(a, b) {
    let sa = cat_grads[a] / (cat_hess[a] + reg_lambda)
    let sb = cat_grads[b] / (cat_hess[b] + reg_lambda)
    sa.compare(sb)
  })
  let mut tot_g = 0.0
  let mut tot_h = 0.0
  for i = 0; i < k; i = i + 1 {
    tot_g += cat_grads[i]
    tot_h += cat_hess[i]
  }
  let parent_score = tot_g * tot_g / (tot_h + reg_lambda)
  let mut best_cut = 1
  let mut best_gain = -1.0
  let mut gl = 0.0
  let mut hl = 0.0
  for s = 0; s < k - 1; s = s + 1 {
    let c = order[s]
    gl += cat_grads[c]
    hl += cat_hess[c]
    let gr = tot_g - gl
    let hr = tot_h - hl
    let gain = gl * gl / (hl + reg_lambda) +
      gr * gr / (hr + reg_lambda) -
      parent_score
    if gain > best_gain {
      best_gain = gain
      best_cut = s + 1
    }
  }
  let left_cats = Array::makei(best_cut, fn(i) { order[i] })
  (left_cats, if best_gain > 0.0 { best_gain } else { 0.0 })
}
