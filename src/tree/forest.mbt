///|
#derive(Eq, @debug.Debug)
pub(all) enum SplitCriterion {
  /// Split quality criterion used by classification trees.
  Gini
  Entropy
}

///|
enum ForestClfNode {
  Leaf(Array[Double])
  Split(Int32, Double, ForestClfNode, ForestClfNode)
}

///|
fn impurity(
  counts : Array[Int32],
  total : Int32,
  crit : SplitCriterion,
) -> Double {
  if total == 0 {
    return 0.0
  }
  let tf = total.to_double()
  match crit {
    Gini => {
      let mut s = 0.0
      for c in counts {
        let p = c.to_double() / tf
        s += p * p
      }
      1.0 - s
    }
    Entropy => {
      let mut h = 0.0
      for c in counts {
        if c > 0 {
          let p = c.to_double() / tf
          h -= p * @math.ln(p)
        }
      }
      h
    }
  }
}

///|
fn build_forest_clf_tree(
  cols : Int32,
  data : Array[Double],
  y : Array[Int32],
  idx : Array[Int32],
  n_classes : Int32,
  depth : Int32,
  max_depth : Int32,
  crit : SplitCriterion,
  extra_random : Bool,
  rng : @moonrand.StdRng,
) -> ForestClfNode {
  let n = idx.length()
  let counts = Array::make(n_classes, 0)
  for i in idx {
    counts[y[i]] += 1
  }
  let probs = Array::makei(n_classes, k => counts[k].to_double() / n.to_double())
  let parent_imp = impurity(counts, n, crit)
  if n < 2 || depth >= max_depth || parent_imp <= 1.0e-12 {
    return ForestClfNode::Leaf(probs)
  }
  let mut best_gain = 0.0
  let mut best_feat = -1
  let mut best_thr = 0.0
  for j = 0; j < cols; j = j + 1 {
    let vals = Array::makei(n, i => data[idx[i] * cols + j])
    vals.sort()
    if vals[0] == vals[n - 1] {
      continue
    }
    let cands : Array[Double] = []
    if extra_random {
      let u = @moonrand.randrange(rng, 10000L).to_double() / 10000.0
      cands.push(vals[0] + u * (vals[n - 1] - vals[0]))
    } else {
      for k = 0; k < n - 1; k = k + 1 {
        if vals[k + 1] > vals[k] + 1.0e-12 {
          cands.push(0.5 * (vals[k] + vals[k + 1]))
        }
      }
    }
    for thr in cands {
      let lc = Array::make(n_classes, 0)
      let rc = Array::make(n_classes, 0)
      let mut ln = 0
      let mut rn = 0
      for i in idx {
        if data[i * cols + j] <= thr {
          lc[y[i]] += 1
          ln += 1
        } else {
          rc[y[i]] += 1
          rn += 1
        }
      }
      if ln == 0 || rn == 0 {
        continue
      }
      let gain = parent_imp -
        ln.to_double() / n.to_double() * impurity(lc, ln, crit) -
        rn.to_double() / n.to_double() * impurity(rc, rn, crit)
      if gain > best_gain {
        best_gain = gain
        best_feat = j
        best_thr = thr
      }
    }
  }
  if best_feat < 0 || best_gain <= 1.0e-12 {
    return ForestClfNode::Leaf(probs)
  }
  let left : Array[Int32] = []
  let right : Array[Int32] = []
  for i in idx {
    if data[i * cols + best_feat] <= best_thr {
      left.push(i)
    } else {
      right.push(i)
    }
  }
  ForestClfNode::Split(
    best_feat,
    best_thr,
    build_forest_clf_tree(
      cols,
      data,
      y,
      left,
      n_classes,
      depth + 1,
      max_depth,
      crit,
      extra_random,
      rng,
    ),
    build_forest_clf_tree(
      cols,
      data,
      y,
      right,
      n_classes,
      depth + 1,
      max_depth,
      crit,
      extra_random,
      rng,
    ),
  )
}

///|
fn eval_forest_clf_node(
  node : ForestClfNode,
  cols : Int32,
  data : Array[Double],
  row : Int32,
) -> Array[Double] {
  match node {
    Leaf(p) => p
    Split(f, t, l, r) =>
      if data[row * cols + f] <= t {
        eval_forest_clf_node(l, cols, data, row)
      } else {
        eval_forest_clf_node(r, cols, data, row)
      }
  }
}

///|
/// Random Forest Classifier supporting `Gini` and `Entropy` split criteria.
pub struct RandomForestClassifier {
  n_estimators : Int32
  max_depth : Int32
  criterion : SplitCriterion
  seed : Int32
  trees : Array[ForestClfNode]
  n_classes : Int32
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates an unfitted random forest classifier with `n_estimators` trees, `max_depth`, split `criterion` and `seed`.
pub fn RandomForestClassifier::new(
  n_estimators~ : Int32 = 15,
  max_depth~ : Int32 = 6,
  criterion~ : SplitCriterion = SplitCriterion::Gini,
  seed~ : Int32 = 42,
) -> RandomForestClassifier raise @spec.Refused {
  if n_estimators <= 0 || max_depth <= 0 {
    raise @spec.Refused::Param("RandomForestClassifier: invalid parameters")
  }
  {
    n_estimators,
    max_depth,
    criterion,
    seed,
    trees: [],
    n_classes: 0,
    in_dim: 0,
    fitted: false,
  }
}

///|
pub fn RandomForestClassifier::fit(
  self : RandomForestClassifier,
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> RandomForestClassifier raise @spec.Refused {
  let (n, cols, data) = @spec.to_flat_2d(x)
  if n != y.length() || n == 0 {
    raise @spec.Refused::Shape("RandomForestClassifier::fit: invalid X/y")
  }
  let mut max_c = 0
  for lbl in y {
    if lbl < 0 {
      raise @spec.Refused::Param("labels must be >= 0")
    }
    if lbl > max_c {
      max_c = lbl
    }
  }
  let nc = max_c + 1
  let rng = @moonrand.seeded(
    Bytes::makei(4, i => ((self.seed >> (i * 8)) & 0xFF).to_byte()),
  )
  let trees : Array[ForestClfNode] = []
  for _t = 0; _t < self.n_estimators; _t = _t + 1 {
    let sample = Array::makei(n, _ => {
      @moonrand.randrange(rng, n.to_int64()).to_int()
    })
    trees.push(
      build_forest_clf_tree(
        cols,
        data,
        y,
        sample,
        nc,
        0,
        self.max_depth,
        self.criterion,
        false,
        rng,
      ),
    )
  }
  {
    n_estimators: self.n_estimators,
    max_depth: self.max_depth,
    criterion: self.criterion,
    seed: self.seed,
    trees,
    n_classes: nc,
    in_dim: cols,
    fitted: true,
  }
}

///|
pub fn RandomForestClassifier::predict_proba(
  self : RandomForestClassifier,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("RandomForestClassifier is not fitted")
  }
  let (n, cols, data) = @spec.to_flat_2d(x)
  if cols != self.in_dim {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let nc = self.n_classes
  let out = Array::make(n * nc, 0.0)
  let inv_t = 1.0 / self.trees.length().to_double()
  for tree in self.trees {
    for i = 0; i < n; i = i + 1 {
      let pv = eval_forest_clf_node(tree, cols, data, i)
      for k = 0; k < nc; k = k + 1 {
        out[i * nc + k] += pv[k] * inv_t
      }
    }
  }
  @spec.from_flat_2d(n, nc, out)
}

///|
pub fn RandomForestClassifier::predict(
  self : RandomForestClassifier,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  let (n, nc, pdata) = @spec.to_flat_2d(self.predict_proba(x))
  let out = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let mut best_k = 0
    let mut best_p = pdata[i * nc]
    for k = 1; k < nc; k = k + 1 {
      if pdata[i * nc + k] > best_p {
        best_p = pdata[i * nc + k]
        best_k = k
      }
    }
    out[i] = best_k
  }
  out
}

///|
pub impl @spec.Classifier for RandomForestClassifier with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Classifier for RandomForestClassifier with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.Classifier for RandomForestClassifier with fn predict_proba(
  self,
  x,
) {
  self.predict_proba(x)
}

///|
/// Extremely Randomized Trees Classifier.
pub struct ExtraTreesClassifier {
  n_estimators : Int32
  max_depth : Int32
  criterion : SplitCriterion
  seed : Int32
  trees : Array[ForestClfNode]
  n_classes : Int32
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates an unfitted extra-trees classifier with `n_estimators` trees, `max_depth`, split `criterion` and `seed`.
pub fn ExtraTreesClassifier::new(
  n_estimators~ : Int32 = 15,
  max_depth~ : Int32 = 6,
  criterion~ : SplitCriterion = SplitCriterion::Gini,
  seed~ : Int32 = 42,
) -> ExtraTreesClassifier raise @spec.Refused {
  if n_estimators <= 0 || max_depth <= 0 {
    raise @spec.Refused::Param("ExtraTreesClassifier: invalid parameters")
  }
  {
    n_estimators,
    max_depth,
    criterion,
    seed,
    trees: [],
    n_classes: 0,
    in_dim: 0,
    fitted: false,
  }
}

///|
pub fn ExtraTreesClassifier::fit(
  self : ExtraTreesClassifier,
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> ExtraTreesClassifier raise @spec.Refused {
  let (n, cols, data) = @spec.to_flat_2d(x)
  if n != y.length() || n == 0 {
    raise @spec.Refused::Shape("ExtraTreesClassifier::fit: invalid X/y")
  }
  let mut max_c = 0
  for lbl in y {
    if lbl < 0 {
      raise @spec.Refused::Param("labels must be >= 0")
    }
    if lbl > max_c {
      max_c = lbl
    }
  }
  let nc = max_c + 1
  let rng = @moonrand.seeded(
    Bytes::makei(4, i => ((self.seed >> (i * 8)) & 0xFF).to_byte()),
  )
  let all_idx = Array::makei(n, i => i)
  let trees : Array[ForestClfNode] = []
  for _t = 0; _t < self.n_estimators; _t = _t + 1 {
    trees.push(
      build_forest_clf_tree(
        cols,
        data,
        y,
        all_idx,
        nc,
        0,
        self.max_depth,
        self.criterion,
        true,
        rng,
      ),
    )
  }
  {
    n_estimators: self.n_estimators,
    max_depth: self.max_depth,
    criterion: self.criterion,
    seed: self.seed,
    trees,
    n_classes: nc,
    in_dim: cols,
    fitted: true,
  }
}

///|
pub fn ExtraTreesClassifier::predict_proba(
  self : ExtraTreesClassifier,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("ExtraTreesClassifier is not fitted")
  }
  let (n, cols, data) = @spec.to_flat_2d(x)
  if cols != self.in_dim {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let nc = self.n_classes
  let out = Array::make(n * nc, 0.0)
  let inv_t = 1.0 / self.trees.length().to_double()
  for tree in self.trees {
    for i = 0; i < n; i = i + 1 {
      let pv = eval_forest_clf_node(tree, cols, data, i)
      for k = 0; k < nc; k = k + 1 {
        out[i * nc + k] += pv[k] * inv_t
      }
    }
  }
  @spec.from_flat_2d(n, nc, out)
}

///|
pub fn ExtraTreesClassifier::predict(
  self : ExtraTreesClassifier,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  let (n, nc, pdata) = @spec.to_flat_2d(self.predict_proba(x))
  let out = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let mut best_k = 0
    let mut best_p = pdata[i * nc]
    for k = 1; k < nc; k = k + 1 {
      if pdata[i * nc + k] > best_p {
        best_p = pdata[i * nc + k]
        best_k = k
      }
    }
    out[i] = best_k
  }
  out
}

///|
pub impl @spec.Classifier for ExtraTreesClassifier with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Classifier for ExtraTreesClassifier with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.Classifier for ExtraTreesClassifier with fn predict_proba(
  self,
  x,
) {
  self.predict_proba(x)
}
