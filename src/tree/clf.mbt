///|
enum ClfNode {
  Leaf(Int32, Array[Double])
  Split(Int32, Double, ClfNode, ClfNode)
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
  let counts = Array::make(n_classes, 0)
  for i in idx {
    if y[i] >= 0 && y[i] < n_classes {
      counts[y[i]] += 1
    }
  }
  let nf = n.to_double()
  let probs = Array::makei(n_classes, fn(c) { counts[c].to_double() / nf })
  let mut maj = 0
  for c = 1; c < n_classes; c = c + 1 {
    if counts[c] > counts[maj] {
      maj = c
    }
  }
  let parent_gini = impurity(counts, n, SplitCriterion::Gini)
  if n < min_samples_split || depth >= max_depth || parent_gini <= 1.0e-12 {
    return ClfNode::Leaf(maj, probs)
  }
  let mut best_gain = 0.0
  let mut best_feat = -1
  let mut best_thr = 0.0
  for j = 0; j < cols; j = j + 1 {
    let vals = Array::makei(n, fn(i) { data[idx[i] * cols + j] })
    vals.sort()
    if vals[0] == vals[n - 1] {
      continue
    }
    for k = 0; k < n - 1; k = k + 1 {
      if vals[k + 1] <= vals[k] + 1.0e-12 {
        continue
      }
      let thr = 0.5 * (vals[k] + vals[k + 1])
      let lc = Array::make(n_classes, 0)
      let rc = Array::make(n_classes, 0)
      let mut l_cnt = 0
      let mut r_cnt = 0
      for i in idx {
        if data[i * cols + j] <= thr {
          lc[y[i]] += 1
          l_cnt += 1
        } else {
          rc[y[i]] += 1
          r_cnt += 1
        }
      }
      if l_cnt == 0 || r_cnt == 0 {
        continue
      }
      let gain = parent_gini -
        l_cnt.to_double() / nf * impurity(lc, l_cnt, SplitCriterion::Gini) -
        r_cnt.to_double() / nf * impurity(rc, r_cnt, SplitCriterion::Gini)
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
