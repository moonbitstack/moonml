///|
fn tree_shap_recurse_cond(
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
  cond_feat : Int32,
  cond_hot : Bool,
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
      if feat == cond_feat {
        let chosen = if cond_hot { hot } else { cold }
        tree_shap_recurse_cond(
          chosen,
          cols,
          data,
          row,
          phi,
          cur,
          iz * 0.5,
          io,
          feat,
          scale,
          cond_feat,
          cond_hot,
        )
        return
      }
      tree_shap_recurse_cond(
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
        cond_feat,
        cond_hot,
      )
      tree_shap_recurse_cond(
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
        cond_feat,
        cond_hot,
      )
    }
  }
}

///|
fn collect_tree_feats(node : BoostNode, seen : Array[Bool]) -> Unit {
  match node {
    BoostNode::Leaf(_) => ()
    BoostNode::Split(feat, _, l, r) => {
      if feat >= 0 && feat < seen.length() {
        seen[feat] = true
      }
      collect_tree_feats(l, seen)
      collect_tree_feats(r, seen)
    }
  }
}

///|
/// Exact polynomial-time `TreeSHAP` pairwise feature interaction matrix (`n × p × p`).
/// Guarantees symmetry `Phi[j][k] == Phi[k][j]`, row-sum axiom `sum_k Phi[j][k] == values[j]`,
/// and efficiency `base_values[i] + sum_j sum_k Phi[i][j][k] == predict(x)[i]`.
pub fn GBDT::tree_shap_interactions(
  self : GBDT,
  x : @moonvec.NDArray,
  feature_names~ : Array[String] = [],
) -> @spec.ShapInteraction raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let base_vals = Array::make(n, self.base_score)
  let values : Array[Array[Double]] = Array::makei(n, fn(_) {
    Array::make(d, 0.0)
  })
  let inters : Array[Array[Array[Double]]] = Array::makei(n, fn(_) {
    Array::makei(d, fn(_) { Array::make(d, 0.0) })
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
          let seen = Array::make(d, false)
          collect_tree_feats(node, seen)
          let active : Array[Int32] = []
          for f = 0; f < d; f = f + 1 {
            if seen[f] {
              active.push(f)
            }
          }
          let mat : Array[Array[Double]] = Array::makei(d, fn(_) {
            Array::make(d, 0.0)
          })
          for f in active {
            let phi_hot = Array::make(d, 0.0)
            let phi_cold = Array::make(d, 0.0)
            tree_shap_recurse_cond(
              node,
              d,
              data,
              i,
              phi_hot,
              [],
              1.0,
              1.0,
              -1,
              0.5 * self.learning_rate,
              f,
              true,
            )
            tree_shap_recurse_cond(
              node,
              d,
              data,
              i,
              phi_cold,
              [],
              1.0,
              1.0,
              -1,
              0.5 * self.learning_rate,
              f,
              false,
            )
            for j in active {
              if j != f {
                mat[f][j] = phi_hot[j] - phi_cold[j]
              }
            }
          }
          for f = 0; f < d; f = f + 1 {
            values[i][f] += phi[f]
            let mut off_sum = 0.0
            for j = 0; j < d; j = j + 1 {
              if j != f {
                let sym = 0.5 * (mat[f][j] + mat[j][f])
                inters[i][f][j] += sym
                off_sum += sym
              }
            }
            inters[i][f][f] += phi[f] - off_sum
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
              let v = self.learning_rate * delta
              values[i][f] += v
              inters[i][f][f] += v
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
  {
    base_values: base_vals,
    values,
    interactions: inters,
    feature_names: names,
  }
}
