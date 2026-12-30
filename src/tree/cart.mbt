///|
enum RegNode {
  Leaf(Double)
  Split(Int32, Double, RegNode, RegNode)
}

///|
fn mean_of(y : Array[Double], idx : Array[Int32]) -> Double {
  let mut s = 0.0
  for i in idx {
    s += y[i]
  }
  s / idx.length().to_double()
}

///|
fn build_reg_tree(
  cols : Int32,
  data : Array[Double],
  y : Array[Double],
  idx : Array[Int32],
  depth : Int32,
  max_depth : Int32,
  min_samples_split : Int32,
  extra_random : Bool,
  rng : @moonrand.StdRng,
) -> RegNode {
  let n = idx.length()
  if n < min_samples_split || depth >= max_depth {
    return RegNode::Leaf(mean_of(y, idx))
  }
  let mut y_sum = 0.0
  let mut y_sq = 0.0
  for i in idx {
    let v = y[i]
    y_sum += v
    y_sq += v * v
  }
  let nf = n.to_double()
  let total_sse = y_sq - y_sum * y_sum / nf
  if total_sse <= 1.0e-12 {
    return RegNode::Leaf(y_sum / nf)
  }
  let mut best_gain = 0.0
  let mut best_feat = -1
  let mut best_thresh = 0.0
  for j = 0; j < cols; j = j + 1 {
    let vals : Array[Double] = []
    for i in idx {
      vals.push(data[i * cols + j])
    }
    vals.sort()
    if vals[0] == vals[n - 1] {
      continue
    }
    let candidates : Array[Double] = []
    if extra_random {
      let u = @moonrand.randrange(rng, 10000L).to_double() / 10000.0
      candidates.push(vals[0] + u * (vals[n - 1] - vals[0]))
    } else {
      for k = 0; k < n - 1; k = k + 1 {
        if vals[k + 1] > vals[k] + 1.0e-12 {
          candidates.push(0.5 * (vals[k] + vals[k + 1]))
        }
      }
    }
    for thr in candidates {
      let mut l_sum = 0.0
      let mut l_cnt = 0
      let mut r_sum = 0.0
      let mut r_cnt = 0
      for i in idx {
        if data[i * cols + j] <= thr {
          l_sum += y[i]
          l_cnt += 1
        } else {
          r_sum += y[i]
          r_cnt += 1
        }
      }
      if l_cnt == 0 || r_cnt == 0 {
        continue
      }
      let score = l_sum * l_sum / l_cnt.to_double() +
        r_sum * r_sum / r_cnt.to_double() -
        y_sum * y_sum / nf
      if score > best_gain {
        best_gain = score
        best_feat = j
        best_thresh = thr
      }
    }
  }
  if best_feat < 0 || best_gain <= 1.0e-12 {
    return RegNode::Leaf(y_sum / nf)
  }
  let best_left : Array[Int32] = []
  let best_right : Array[Int32] = []
  for i in idx {
    if data[i * cols + best_feat] <= best_thresh {
      best_left.push(i)
    } else {
      best_right.push(i)
    }
  }
  RegNode::Split(
    best_feat,
    best_thresh,
    build_reg_tree(
      cols,
      data,
      y,
      best_left,
      depth + 1,
      max_depth,
      min_samples_split,
      extra_random,
      rng,
    ),
    build_reg_tree(
      cols,
      data,
      y,
      best_right,
      depth + 1,
      max_depth,
      min_samples_split,
      extra_random,
      rng,
    ),
  )
}

///|
fn eval_reg_node(
  node : RegNode,
  cols : Int32,
  data : Array[Double],
  row : Int32,
) -> Double {
  match node {
    RegNode::Leaf(v) => v
    RegNode::Split(feat, thr, left, right) =>
      if data[row * cols + feat] <= thr {
        eval_reg_node(left, cols, data, row)
      } else {
        eval_reg_node(right, cols, data, row)
      }
  }
}

///|
/// CART regression tree with axis-aligned splits that minimise squared error.
pub struct DecisionTreeRegressor {
  max_depth : Int32
  min_samples_split : Int32
  root : RegNode?
  in_dim : Int32
}

///|
/// Creates an unfitted regression tree with `max_depth` (default `6`) and `min_samples_split` (default `2`).
pub fn DecisionTreeRegressor::new(
  max_depth~ : Int32 = 6,
  min_samples_split~ : Int32 = 2,
) -> DecisionTreeRegressor raise @spec.Refused {
  if max_depth <= 0 || min_samples_split < 2 {
    raise @spec.Refused::Param("invalid DecisionTreeRegressor params")
  }
  DecisionTreeRegressor::{
    max_depth,
    min_samples_split,
    root: None,
    in_dim: 0,
  }
}

///|
pub fn DecisionTreeRegressor::fit(
  self : DecisionTreeRegressor,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> DecisionTreeRegressor raise @spec.Refused {
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if rows != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  let idx = Array::makei(rows, fn(i) { i })
  let rng = @moonrand.seeded(b"dt")
  let root = build_reg_tree(
    cols,
    data,
    y,
    idx,
    0,
    self.max_depth,
    self.min_samples_split,
    false,
    rng,
  )
  DecisionTreeRegressor::{
    max_depth: self.max_depth,
    min_samples_split: self.min_samples_split,
    root: Some(root),
    in_dim: cols,
  }
}

///|
pub fn DecisionTreeRegressor::predict(
  self : DecisionTreeRegressor,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  match self.root {
    None =>
      raise @spec.Refused::NotFitted("DecisionTreeRegressor is not fitted")
    Some(root) => {
      let (rows, cols, data) = @spec.to_flat_2d(x)
      if cols != self.in_dim {
        raise @spec.Refused::Shape("feature dimension mismatch")
      }
      Array::makei(rows, fn(i) { eval_reg_node(root, cols, data, i) })
    }
  }
}

///|
pub impl @spec.Regressor for DecisionTreeRegressor with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for DecisionTreeRegressor with fn predict(self, x) {
  self.predict(x)
}
