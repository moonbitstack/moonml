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
  let best_left : Array[Int32] = []
  let best_right : Array[Int32] = []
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
      let lo = vals[0]
      let hi = vals[n - 1]
      let u = @moonrand.randrange(rng, 10000L).to_double() / 10000.0
      candidates.push(lo + u * (hi - lo))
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
  for i in idx {
    if data[i * cols + best_feat] <= best_thresh {
      best_left.push(i)
    } else {
      best_right.push(i)
    }
  }
  let left_node = build_reg_tree(
    cols,
    data,
    y,
    best_left,
    depth + 1,
    max_depth,
    min_samples_split,
    extra_random,
    rng,
  )
  let right_node = build_reg_tree(
    cols,
    data,
    y,
    best_right,
    depth + 1,
    max_depth,
    min_samples_split,
    extra_random,
    rng,
  )
  RegNode::Split(best_feat, best_thresh, left_node, right_node)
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

///|
/// Random forest of CART regression trees, each fitted on a bootstrap resample; predictions average the trees.
pub struct RandomForestRegressor {
  n_estimators : Int32
  max_depth : Int32
  min_samples_split : Int32
  seed : Int32
  mut trees : Array[RegNode]
  mut in_dim : Int32
}

///|
/// Creates an unfitted random forest with `n_estimators` trees (default `10`), `max_depth` (default `6`) and `seed` (default `42`).
pub fn RandomForestRegressor::new(
  n_estimators~ : Int32 = 10,
  max_depth~ : Int32 = 6,
  min_samples_split~ : Int32 = 2,
  seed~ : Int32 = 42,
) -> RandomForestRegressor raise @spec.Refused {
  if n_estimators <= 0 || max_depth <= 0 || min_samples_split < 2 {
    raise @spec.Refused::Param("invalid RandomForestRegressor params")
  }
  RandomForestRegressor::{
    n_estimators,
    max_depth,
    min_samples_split,
    seed,
    trees: [],
    in_dim: 0,
  }
}

///|
pub fn RandomForestRegressor::fit(
  self : RandomForestRegressor,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> RandomForestRegressor raise @spec.Refused {
  let (n, cols, data) = @spec.to_flat_2d(x)
  if n != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  let rng = @moonrand.seeded(
    Bytes::makei(4, fn(i) { ((self.seed >> (i * 8)) & 0xFF).to_byte() }),
  )
  let trees : Array[RegNode] = []
  for _t = 0; _t < self.n_estimators; _t = _t + 1 {
    let boot = Array::makei(n, fn(_) {
      @moonrand.randrange(rng, n.to_int64()).to_int()
    })
    trees.push(
      build_reg_tree(
        cols,
        data,
        y,
        boot,
        0,
        self.max_depth,
        self.min_samples_split,
        false,
        rng,
      ),
    )
  }
  RandomForestRegressor::{
    n_estimators: self.n_estimators,
    max_depth: self.max_depth,
    min_samples_split: self.min_samples_split,
    seed: self.seed,
    trees,
    in_dim: cols,
  }
}

///|
pub fn RandomForestRegressor::predict(
  self : RandomForestRegressor,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if self.trees.is_empty() {
    raise @spec.Refused::NotFitted("RandomForestRegressor is not fitted")
  }
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.in_dim {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let m = self.trees.length().to_double()
  let out = Array::make(rows, 0.0)
  for i = 0; i < rows; i = i + 1 {
    let mut s = 0.0
    for tree in self.trees {
      s += eval_reg_node(tree, cols, data, i)
    }
    out[i] = s / m
  }
  out
}

///|
pub impl @spec.Regressor for RandomForestRegressor with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for RandomForestRegressor with fn predict(self, x) {
  self.predict(x)
}

///|
/// Extreme-random-trees regressor whose splits choose random thresholds among candidate feature values.
pub struct ExtraTreesRegressor {
  n_estimators : Int32
  max_depth : Int32
  min_samples_split : Int32
  seed : Int32
  trees : Array[RegNode]
  in_dim : Int32
}

///|
/// Creates an unfitted extra-trees regressor with `n_estimators` trees (default `10`), `max_depth` (default `6`) and `seed` (default `42`).
pub fn ExtraTreesRegressor::new(
  n_estimators~ : Int32 = 10,
  max_depth~ : Int32 = 6,
  min_samples_split~ : Int32 = 2,
  seed~ : Int32 = 42,
) -> ExtraTreesRegressor raise @spec.Refused {
  if n_estimators <= 0 || max_depth <= 0 || min_samples_split < 2 {
    raise @spec.Refused::Param("invalid ExtraTreesRegressor params")
  }
  ExtraTreesRegressor::{
    n_estimators,
    max_depth,
    min_samples_split,
    seed,
    trees: [],
    in_dim: 0,
  }
}

///|
pub fn ExtraTreesRegressor::fit(
  self : ExtraTreesRegressor,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> ExtraTreesRegressor raise @spec.Refused {
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if rows != y.length() {
    raise @spec.Refused::Shape("X rows must match y length")
  }
  let rng = @moonrand.seeded(
    Bytes::makei(4, fn(i) { ((self.seed >> (i * 8)) & 0xFF).to_byte() }),
  )
  let trees : Array[RegNode] = []
  let idx = Array::makei(rows, fn(i) { i })
  for _t = 0; _t < self.n_estimators; _t = _t + 1 {
    trees.push(
      build_reg_tree(
        cols,
        data,
        y,
        idx,
        0,
        self.max_depth,
        self.min_samples_split,
        true,
        rng,
      ),
    )
  }
  ExtraTreesRegressor::{
    n_estimators: self.n_estimators,
    max_depth: self.max_depth,
    min_samples_split: self.min_samples_split,
    seed: self.seed,
    trees,
    in_dim: cols,
  }
}

///|
pub fn ExtraTreesRegressor::predict(
  self : ExtraTreesRegressor,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if self.trees.is_empty() {
    raise @spec.Refused::NotFitted("ExtraTreesRegressor is not fitted")
  }
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.in_dim {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let m = self.trees.length().to_double()
  let out = Array::make(rows, 0.0)
  for i = 0; i < rows; i = i + 1 {
    let mut s = 0.0
    for tree in self.trees {
      s += eval_reg_node(tree, cols, data, i)
    }
    out[i] = s / m
  }
  out
}

///|
pub impl @spec.Regressor for ExtraTreesRegressor with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for ExtraTreesRegressor with fn predict(self, x) {
  self.predict(x)
}

///|
enum ClfNode {
  Leaf(Int32, Array[Double])
  Split(Int32, Double, ClfNode, ClfNode)
}

///|
fn class_probs(
  y : Array[Int32],
  idx : Array[Int32],
  n_classes : Int32,
) -> (Int32, Array[Double]) {
  let counts = Array::make(n_classes, 0)
  for i in idx {
    let c = y[i]
    if c >= 0 && c < n_classes {
      counts[c] += 1
    }
  }
  let nf = idx.length().to_double()
  let probs = Array::makei(n_classes, fn(c) { counts[c].to_double() / nf })
  let mut best_c = 0
  for c = 1; c < n_classes; c = c + 1 {
    if counts[c] > counts[best_c] {
      best_c = c
    }
  }
  (best_c, probs)
}

///|
fn gini_impurity(counts : Array[Int32], total : Int32) -> Double {
  if total == 0 {
    return 0.0
  }
  let tf = total.to_double()
  let mut sum_sq = 0.0
  for c in counts {
    let p = c.to_double() / tf
    sum_sq += p * p
  }
  1.0 - sum_sq
}

///|
fn build_clf_tree(
  cols : Int32,
  data : Array[Double],
  y : Array[Int32],
  idx : Array[Int32],
  n_classes : Int32,
  depth : Int32,
  max_depth : Int32,
  min_samples_split : Int32,
) -> ClfNode {
  let n = idx.length()
  let (maj, probs) = class_probs(y, idx, n_classes)
  if n < min_samples_split || depth >= max_depth {
    return ClfNode::Leaf(maj, probs)
  }
  let total_counts = Array::make(n_classes, 0)
  for i in idx {
    total_counts[y[i]] += 1
  }
  let parent_gini = gini_impurity(total_counts, n)
  if parent_gini <= 1.0e-12 {
    return ClfNode::Leaf(maj, probs)
  }
  let nf = n.to_double()
  let mut best_gain = 0.0
  let mut best_feat = -1
  let mut best_thr = 0.0
  for j = 0; j < cols; j = j + 1 {
    let vals : Array[Double] = []
    for i in idx {
      vals.push(data[i * cols + j])
    }
    vals.sort()
    if vals[0] == vals[n - 1] {
      continue
    }
    for k = 0; k < n - 1; k = k + 1 {
      if vals[k + 1] <= vals[k] + 1.0e-12 {
        continue
      }
      let thr = 0.5 * (vals[k] + vals[k + 1])
      let l_counts = Array::make(n_classes, 0)
      let r_counts = Array::make(n_classes, 0)
      let mut l_cnt = 0
      let mut r_cnt = 0
      for i in idx {
        if data[i * cols + j] <= thr {
          l_counts[y[i]] += 1
          l_cnt += 1
        } else {
          r_counts[y[i]] += 1
          r_cnt += 1
        }
      }
      if l_cnt == 0 || r_cnt == 0 {
        continue
      }
      let weighted = l_cnt.to_double() / nf * gini_impurity(l_counts, l_cnt) +
        r_cnt.to_double() / nf * gini_impurity(r_counts, r_cnt)
      let gain = parent_gini - weighted
      if gain > best_gain {
        best_gain = gain
        best_feat = j
        best_thr = thr
      }
    }
  }
  if best_feat < 0 || best_gain <= 1.0e-12 {
    return ClfNode::Leaf(maj, probs)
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
  ClfNode::Split(
    best_feat,
    best_thr,
    build_clf_tree(
      cols,
      data,
      y,
      left_idx,
      n_classes,
      depth + 1,
      max_depth,
      min_samples_split,
    ),
    build_clf_tree(
      cols,
      data,
      y,
      right_idx,
      n_classes,
      depth + 1,
      max_depth,
      min_samples_split,
    ),
  )
}

///|
fn eval_clf_node(
  node : ClfNode,
  cols : Int32,
  data : Array[Double],
  row : Int32,
) -> (Int32, Array[Double]) {
  match node {
    ClfNode::Leaf(c, probs) => (c, probs)
    ClfNode::Split(feat, thr, left, right) =>
      if data[row * cols + feat] <= thr {
        eval_clf_node(left, cols, data, row)
      } else {
        eval_clf_node(right, cols, data, row)
      }
  }
}

///|
/// CART classification tree with axis-aligned splits and majority-vote leaf predictions.
pub struct DecisionTreeClassifier {
  max_depth : Int32
  min_samples_split : Int32
  n_classes : Int32
  root : ClfNode?
  in_dim : Int32
}

///|
/// Creates an unfitted classification tree with `max_depth` (default `6`) and `min_samples_split` (default `2`).
pub fn DecisionTreeClassifier::new(
  max_depth~ : Int32 = 6,
  min_samples_split~ : Int32 = 2,
) -> DecisionTreeClassifier raise @spec.Refused {
  if max_depth <= 0 || min_samples_split < 2 {
    raise @spec.Refused::Param("invalid DecisionTreeClassifier params")
  }
  DecisionTreeClassifier::{
    max_depth,
    min_samples_split,
    n_classes: 0,
    root: None,
    in_dim: 0,
  }
}

///|
pub fn DecisionTreeClassifier::fit(
  self : DecisionTreeClassifier,
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> DecisionTreeClassifier raise @spec.Refused {
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if rows != y.length() || y.is_empty() {
    raise @spec.Refused::Shape("X rows must match non-empty y length")
  }
  let mut max_c = 0
  for c in y {
    if c < 0 {
      raise @spec.Refused::Param("class labels must be non-negative")
    }
    if c > max_c {
      max_c = c
    }
  }
  let n_classes = max_c + 1
  let idx = Array::makei(rows, fn(i) { i })
  let root = build_clf_tree(
    cols,
    data,
    y,
    idx,
    n_classes,
    0,
    self.max_depth,
    self.min_samples_split,
  )
  DecisionTreeClassifier::{
    max_depth: self.max_depth,
    min_samples_split: self.min_samples_split,
    n_classes,
    root: Some(root),
    in_dim: cols,
  }
}

///|
pub fn DecisionTreeClassifier::predict(
  self : DecisionTreeClassifier,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  match self.root {
    None =>
      raise @spec.Refused::NotFitted("DecisionTreeClassifier is not fitted")
    Some(root) => {
      let (rows, cols, data) = @spec.to_flat_2d(x)
      if cols != self.in_dim {
        raise @spec.Refused::Shape("feature dimension mismatch")
      }
      Array::makei(rows, fn(i) { eval_clf_node(root, cols, data, i).0 })
    }
  }
}

///|
pub fn DecisionTreeClassifier::predict_proba(
  self : DecisionTreeClassifier,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  match self.root {
    None =>
      raise @spec.Refused::NotFitted("DecisionTreeClassifier is not fitted")
    Some(root) => {
      let (rows, cols, data) = @spec.to_flat_2d(x)
      if cols != self.in_dim {
        raise @spec.Refused::Shape("feature dimension mismatch")
      }
      let out = Array::make(rows * self.n_classes, 0.0)
      for i = 0; i < rows; i = i + 1 {
        let (_, probs) = eval_clf_node(root, cols, data, i)
        for c = 0; c < self.n_classes; c = c + 1 {
          out[i * self.n_classes + c] = probs[c]
        }
      }
      @spec.from_flat_2d(rows, self.n_classes, out)
    }
  }
}

///|
pub impl @spec.Classifier for DecisionTreeClassifier with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Classifier for DecisionTreeClassifier with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.Classifier for DecisionTreeClassifier with fn predict_proba(
  self,
  x,
) {
  self.predict_proba(x)
}
