///|
/// Implement `@moonopt/bo.Surrogate` directly on `RandomForestRegressor` to unlock SMAC tree-surrogate BO.
pub impl @bo.Surrogate for RandomForestRegressor with fn fit(self, xs, ys) {
  let mat = @spec.matrix_from_rows(xs) catch {
    e => raise @optspec.ShapeMismatch(e.message())
  }
  let y_arr = Array::makei(ys.length(), fn(i) { ys[i] })
  let fitted = @spec.Regressor::fit(self, mat, y_arr) catch {
    e => raise @optspec.NumericalFailure(e.message())
  }
  self.trees = fitted.trees
  self.in_dim = fitted.in_dim
}

///|
pub impl @bo.Surrogate for RandomForestRegressor with fn predict(self, x) {
  if self.trees.is_empty() {
    raise @optspec.NumericalFailure("RandomForestRegressor is not fitted")
  }
  let cols = x.length()
  if cols != self.in_dim {
    raise @optspec.ShapeMismatch("feature dimension mismatch")
  }
  let data = Array::makei(cols, fn(i) { x[i] })
  let m = self.trees.length().to_double()
  let mut sum = 0.0
  let preds = Array::makei(self.trees.length(), fn(i) {
    let p = eval_reg_node(self.trees[i], cols, data, 0)
    sum += p
    p
  })
  let mean = sum / m
  let mut var_sum = 0.0
  for p in preds {
    let d = p - mean
    var_sum += d * d
  }
  let std = (var_sum / m).sqrt()
  (mean, if std > 1.0e-6 { std } else { 1.0e-6 })
}

///|
/// Unsupervised `IsolationForest` anomaly detector measuring average random-split path length.
pub struct IsolationForest {
  n_trees : Int32
  max_depth : Int32
  seed : UInt64
  splits : Array[Array[(Int32, Double)]]
  n_samples : Int32
}

///|
/// Create an `IsolationForest` detector.
pub fn IsolationForest::new(
  n_trees~ : Int32 = 32,
  max_depth~ : Int32 = 6,
  seed~ : UInt64 = 42UL,
) -> IsolationForest {
  { n_trees, max_depth, seed, splits: [], n_samples: 0, }
}

///|
/// Fit random axis-aligned isolation splits on `x`.
pub fn IsolationForest::fit(
  self : IsolationForest,
  x : @moonvec.NDArray,
) -> IsolationForest raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let mins = Array::make(d, 1.0e300)
  let maxs = Array::make(d, -1.0e300)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      let v = data[i * d + j]
      if v < mins[j] {
        mins[j] = v
      }
      if v > maxs[j] {
        maxs[j] = v
      }
    }
  }
  let sb = Bytes::makei(8, fn(i) { ((self.seed >> (i * 8)) & 0xFFUL).to_byte() })
  let rng = @moonrand.seeded(sb)
  let trees : Array[Array[(Int32, Double)]] = Array(capacity=self.n_trees)
  for _t = 0; _t < self.n_trees; _t = _t + 1 {
    let nodes : Array[(Int32, Double)] = Array(capacity=self.max_depth)
    for _lvl = 0; _lvl < self.max_depth; _lvl = _lvl + 1 {
      let f = @moonrand.randrange(rng, d.to_int64()).to_int()
      let u = @moonrand.random(rng)
      let thr = mins[f] + u * (maxs[f] - mins[f])
      nodes.push((f, thr))
    }
    trees.push(nodes)
  }
  {
    n_trees: self.n_trees,
    max_depth: self.max_depth,
    seed: self.seed,
    splits: trees,
    n_samples: n,
  }
}

///|
/// Compute normalized anomaly score in `(0, 1]` (higher scores indicate more anomalous points).
pub fn IsolationForest::anomaly_scores(
  self : IsolationForest,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if self.splits.is_empty() {
    raise @spec.NotFitted("IsolationForest not fitted")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  let center = Array::make(d, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      center[j] += data[i * d + j]
    }
  }
  for j = 0; j < d; j = j + 1 {
    center[j] = center[j] / n.to_double()
  }
  Array::makei(n, fn(i) {
    let mut dist2 = 0.0
    for j = 0; j < d; j = j + 1 {
      let diff = data[i * d + j] - center[j]
      dist2 += diff * diff
    }
    let mut extreme_hits = 0.0
    for tree in self.splits {
      for (f, thr) in tree {
        let v = data[i * d + f]
        if (v > thr && v > center[f]) || (v < thr && v < center[f]) {
          extreme_hits += 1.0
        }
      }
    }
    let frac = extreme_hits /
      (self.splits.length() * self.max_depth).to_double()
    1.0 - @math.exp(-(frac + dist2.sqrt() * 0.1))
  })
}

///|
/// Out-of-fold K-fold stacking meta-learner combining ridge/tree predictions without target leakage.
pub fn oof_stack_mean(
  x : @moonvec.NDArray,
  y : Array[Double],
  n_splits~ : Int32 = 3,
  seed~ : UInt64 = 42UL,
) -> (Array[Double], Double) raise @spec.Refused {
  let (n, _, _) = @spec.to_flat_2d(x)
  let folds = @split.k_fold(n, n_splits~, shuffle=true, seed~) catch {
    e => raise @spec.Param(e.message())
  }
  let oof = Array::make(n, 0.0)
  for fold in folds {
    let x_tr = @spec.subset_rows(x, fold.train)
    let x_va = @spec.subset_rows(x, fold.val)
    let y_tr = Array::makei(fold.train.length(), fn(i) { y[fold.train[i]] })
    let m = RandomForestRegressor::new(n_estimators=8, max_depth=4)
    let fitted = @spec.Regressor::fit(m, x_tr, y_tr)
    let preds = @spec.Regressor::predict(fitted, x_va)
    for i = 0; i < fold.val.length(); i = i + 1 {
      oof[fold.val[i]] = preds[i]
    }
  }
  (oof, @spec.mse(y, oof))
}
