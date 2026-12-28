///|
fn sigmoid_clf(z : Double) -> Double {
  if z >= 0.0 {
    1.0 / (1.0 + @math.exp(-z))
  } else {
    let e = @math.exp(z)
    e / (1.0 + e)
  }
}

///|
/// Binary Gradient Boosted Decision Tree Classifier supporting `Exact`, `Histogram`,
/// `SecondOrder`, and `Symmetric` oblivious trees, with optional GOSS top/other sampling.
pub struct GBDTClassifier {
  n_estimators : Int32
  learning_rate : Double
  max_depth : Int32
  reg_lambda : Double
  strategy : BoostStrategy
  use_goss : Bool
  goss_top_rate : Double
  base_logit : Double
  trees : Array[BoostTree]
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates an unfitted gradient-boosted classifier with `n_estimators` trees, `learning_rate`, `max_depth`, `reg_lambda` and `strategy`.
pub fn GBDTClassifier::new(
  n_estimators~ : Int32 = 20,
  learning_rate~ : Double = 0.2,
  max_depth~ : Int32 = 2,
  reg_lambda~ : Double = 1.0,
  strategy~ : BoostStrategy = BoostStrategy::SecondOrder,
  use_goss~ : Bool = false,
  goss_top_rate~ : Double = 0.4,
) -> GBDTClassifier raise @spec.Refused {
  if n_estimators <= 0 || learning_rate <= 0.0 || max_depth <= 0 {
    raise @spec.Refused::Param("GBDTClassifier: invalid parameters")
  }
  if goss_top_rate <= 0.0 || goss_top_rate > 1.0 {
    raise @spec.Refused::Param(
      "GBDTClassifier: goss_top_rate must be in (0, 1]",
    )
  }
  {
    n_estimators,
    learning_rate,
    max_depth,
    reg_lambda,
    strategy,
    use_goss,
    goss_top_rate,
    base_logit: 0.0,
    trees: [],
    in_dim: 0,
    fitted: false,
  }
}

///|
pub fn GBDTClassifier::fit(
  self : GBDTClassifier,
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> GBDTClassifier raise @spec.Refused {
  let (n, cols, data) = @spec.to_flat_2d(x)
  if n != y.length() || n < 2 {
    raise @spec.Refused::Shape("GBDTClassifier::fit: invalid X/y")
  }
  let mut pos = 0.0
  for lbl in y {
    if lbl > 0 {
      pos += 1.0
    }
  }
  let p_avg = (pos / n.to_double()).max(1.0e-6).min(1.0 - 1.0e-6)
  let base_logit = @math.ln(p_avg / (1.0 - p_avg))
  let logits = Array::make(n, base_logit)
  let trees : Array[BoostTree] = []
  let all_idx = Array::makei(n, i => i)
  for _m = 0; _m < self.n_estimators; _m = _m + 1 {
    let grad = Array::make(n, 0.0)
    let hess = Array::make(n, 0.0)
    for i = 0; i < n; i = i + 1 {
      let pr = sigmoid_clf(logits[i])
      let yi = if y[i] > 0 { 1.0 } else { 0.0 }
      grad[i] = pr - yi
      hess[i] = (pr * (1.0 - pr)).max(1.0e-6)
    }
    let active_idx : Array[Int32] = if self.use_goss && n >= 8 {
      let order = Array::makei(n, i => i)
      order.sort_by((a, b) => grad[b].abs().compare(grad[a].abs()))
      let mut top_k = (n.to_double() * self.goss_top_rate).to_int()
      if top_k < 2 {
        top_k = 2
      }
      let keep : Array[Int32] = []
      for i = 0; i < top_k; i = i + 1 {
        keep.push(order[i])
      }
      // Deterministic stride subsample of remaining small-gradient rows
      let rem = n - top_k
      let take_rem = (rem + 1) / 2
      for r = 0; r < take_rem; r = r + 1 {
        keep.push(order[top_k + r * 2])
      }
      keep
    } else {
      all_idx
    }
    let tree : BoostTree = match self.strategy {
      BoostStrategy::Exact => {
        let neg_grad = grad.map(g => -g)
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
            active_idx,
            0,
            self.max_depth,
            self.reg_lambda,
            true,
            true,
          ),
        )
      BoostStrategy::SecondOrder =>
        BoostTree::SplitTree(
          build_hist_or_second_order(
            cols,
            data,
            grad,
            hess,
            active_idx,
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
      logits[i] += self.learning_rate * step
    }
    trees.push(tree)
  }
  {
    n_estimators: self.n_estimators,
    learning_rate: self.learning_rate,
    max_depth: self.max_depth,
    reg_lambda: self.reg_lambda,
    strategy: self.strategy,
    use_goss: self.use_goss,
    goss_top_rate: self.goss_top_rate,
    base_logit,
    trees,
    in_dim: cols,
    fitted: true,
  }
}

///|
pub fn GBDTClassifier::predict_proba(
  self : GBDTClassifier,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("GBDTClassifier is not fitted")
  }
  let (n, cols, data) = @spec.to_flat_2d(x)
  if cols != self.in_dim {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let logits = Array::make(n, self.base_logit)
  for tree in self.trees {
    match tree {
      BoostTree::Cart(dt) => {
        let step = dt.predict(x)
        for i = 0; i < n; i = i + 1 {
          logits[i] += self.learning_rate * step[i]
        }
      }
      BoostTree::SplitTree(node) =>
        for i = 0; i < n; i = i + 1 {
          logits[i] += self.learning_rate * eval_boost_node(node, cols, data, i)
        }
      BoostTree::Oblivious(sp, lv) =>
        for i = 0; i < n; i = i + 1 {
          logits[i] += self.learning_rate *
            eval_oblivious(sp, lv, cols, data, i)
        }
    }
  }
  let out = Array::make(n * 2, 0.0)
  for i = 0; i < n; i = i + 1 {
    let p1 = sigmoid_clf(logits[i])
    out[i * 2] = 1.0 - p1
    out[i * 2 + 1] = p1
  }
  @spec.from_flat_2d(n, 2, out)
}

///|
pub fn GBDTClassifier::predict(
  self : GBDTClassifier,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  let (n, _, pdata) = @spec.to_flat_2d(self.predict_proba(x))
  Array::makei(n, i => if pdata[i * 2 + 1] >= 0.5 { 1 } else { 0 })
}

///|
pub impl @spec.Classifier for GBDTClassifier with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Classifier for GBDTClassifier with fn predict(self, x) {
  self.predict(x)
}

///|
pub impl @spec.Classifier for GBDTClassifier with fn predict_proba(self, x) {
  self.predict_proba(x)
}
