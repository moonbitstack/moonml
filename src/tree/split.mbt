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
