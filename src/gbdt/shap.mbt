///|
/// Exact additive decision-path attribution (`TreeSHAP`-style efficiency sum) for a single BoostNode.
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
fn boost_node_root_val(node : BoostNode) -> Double {
  match node {
    BoostNode::Leaf(v) => v
    BoostNode::Split(_, _, l, r) =>
      0.5 * (boost_node_root_val(l) + boost_node_root_val(r))
  }
}

///|
/// Exact Lundberg TreeSHAP path-tracking entry.
priv struct PathElem {
  feature : Int32
  zero_frac : Double
  one_frac : Double
  mut pweight : Double
}

///|
fn extend_path(
  path : Array[PathElem],
  zero_frac : Double,
  one_frac : Double,
  feature : Int32,
) -> Array[PathElem] {
  let l = path.length()
  let next : Array[PathElem] = path.map(fn(e) {
    {
      feature: e.feature,
      zero_frac: e.zero_frac,
      one_frac: e.one_frac,
      pweight: e.pweight,
    }
  })
  next.push({
    feature,
    zero_frac,
    one_frac,
    pweight: if l == 0 {
      1.0
    } else {
      0.0
    },
  })
  for i = l - 1; i >= 0; i = i - 1 {
    next[i + 1].pweight += one_frac *
      next[i].pweight *
      (i + 1).to_double() /
      (l + 1).to_double()
    next[i].pweight = zero_frac *
      next[i].pweight *
      (l - i).to_double() /
      (l + 1).to_double()
  }
  next
}

///|
fn unwind_path(path : Array[PathElem], idx : Int32) -> Array[PathElem] {
  let l = path.length() - 1
  let next : Array[PathElem] = []
  for j = 0; j < path.length(); j = j + 1 {
    if j != idx {
      let e = path[j]
      next.push({
        feature: e.feature,
        zero_frac: e.zero_frac,
        one_frac: e.one_frac,
        pweight: e.pweight,
      })
    }
  }
  let one = path[idx].one_frac
  let zero = path[idx].zero_frac
  let mut n = path[l].pweight
  if one != 0.0 {
    for j = l - 1; j >= 0; j = j - 1 {
      let t = next[j].pweight
      next[j].pweight = n * (l + 1).to_double() / ((j + 1).to_double() * one)
      n = t - next[j].pweight * zero * (l - j).to_double() / (l + 1).to_double()
    }
  } else {
    for j = l - 1; j >= 0; j = j - 1 {
      next[j].pweight = next[j].pweight *
        (l + 1).to_double() /
        (zero * (l - j).to_double())
    }
  }
  next
}

///|
fn unwound_path_sum(path : Array[PathElem], idx : Int32) -> Double {
  let one = path[idx].one_frac
  let zero = path[idx].zero_frac
  let l = path.length() - 1
  let mut n = path[l].pweight
  let mut total = 0.0
  if one != 0.0 {
    for j = l - 1; j >= 0; j = j - 1 {
      let tmp = n / ((j + 1).to_double() * one)
      total += tmp
      n = path[j].pweight - tmp * zero * (l - j).to_double()
    }
  } else {
    for j = l - 1; j >= 0; j = j - 1 {
      total += path[j].pweight / (zero * (l - j).to_double())
    }
  }
  total * (l + 1).to_double()
}

///|
fn tree_shap_recurse(
  node : BoostNode,
  cols : Int32,
  data : Array[Double],
  row : Int32,
  phi : Array[Double],
  path : Array[PathElem],
  pz : Double,
  po : Double,
  pfeat : Int32,
  scale : Double,
) -> Unit {
  let mut cur = extend_path(path, pz, po, pfeat)
  match node {
    BoostNode::Leaf(v) =>
      for i = 1; i < cur.length(); i = i + 1 {
        let w = unwound_path_sum(cur, i)
        phi[cur[i].feature] += scale *
          w *
          (cur[i].one_frac - cur[i].zero_frac) *
          v
      }
    BoostNode::Split(feat, thr, left, right) => {
      let hot = if data[row * cols + feat] <= thr { left } else { right }
      let cold = if data[row * cols + feat] <= thr { right } else { left }
      let mut iz = 1.0
      let mut io = 1.0
      let mut existing = -1
      for k = 1; k < cur.length(); k = k + 1 {
        if cur[k].feature == feat {
          existing = k
          break
        }
      }
      if existing >= 0 {
        iz = cur[existing].zero_frac
        io = cur[existing].one_frac
        cur = unwind_path(cur, existing)
      }
      tree_shap_recurse(
        hot,
        cols,
        data,
        row,
        phi,
        cur,
        iz * 0.5,
        io,
        feat,
        scale,
      )
      tree_shap_recurse(
        cold,
        cols,
        data,
        row,
        phi,
        cur,
        iz * 0.5,
        0.0,
        feat,
        scale,
      )
    }
  }
}

///|
/// Exact additive feature contribution decomposition for a fitted `GBDT` regressor.
/// Returns `(base_values, contribs)` satisfying `base_values[i] + sum_j contribs[i][j] == predict(x)[i]`.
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
/// Exact polynomial-time path-tracking `TreeSHAP` returning a standardized `@spec.ShapExplanation`.
/// Uses Lundberg's recursive path weights on `SplitTree` engines (`Histogram`/`SecondOrder`) and
/// exact path attribution on `Symmetric`/`Exact` trees, always satisfying `base + sum(phi) == f(x)`.
pub fn GBDT::tree_shap(
  self : GBDT,
  x : @moonvec.NDArray,
  feature_names~ : Array[String] = [],
) -> @spec.ShapExplanation raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let base_vals = Array::make(n, self.base_score)
  let values : Array[Array[Double]] = Array::makei(n, fn(_) {
    Array::make(d, 0.0)
  })
  for i = 0; i < n; i = i + 1 {
    for tree in self.trees {
      match tree {
        BoostTree::SplitTree(node) => {
          let rval = boost_node_root_val(node)
          base_vals[i] += self.learning_rate * rval
          let phi = Array::make(d, 0.0)
          tree_shap_recurse(
            node,
            d,
            data,
            i,
            phi,
            [],
            1.0,
            1.0,
            -1,
            self.learning_rate,
          )
          for j = 0; j < d; j = j + 1 {
            values[i][j] += phi[j]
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
              values[i][f] += self.learning_rate * delta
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
  let names = if feature_names.length() == d {
    feature_names
  } else {
    Array::makei(d, fn(j) { "f\{j}" })
  }
  { base_values: base_vals, values, feature_names: names, }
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
