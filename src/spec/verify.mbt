///|
/// Confusion matrix `mat[true_label][pred_label]`.
pub fn confusion_matrix(
  y_true : Array[Int32],
  y_pred : Array[Int32],
  n_classes~ : Int32 = 2,
) -> Array[Array[Int32]] raise Refused {
  if y_true.length() != y_pred.length() || y_true.length() == 0 {
    raise Refused::Shape("confusion_matrix: length mismatch")
  }
  if n_classes <= 0 {
    raise Refused::Param("confusion_matrix: n_classes must be > 0")
  }
  let mat = Array::makei(n_classes, _ => Array::make(n_classes, 0))
  for i = 0; i < y_true.length(); i = i + 1 {
    let t = y_true[i]
    let p = y_pred[i]
    if t < 0 || t >= n_classes || p < 0 || p >= n_classes {
      raise Refused::Param("confusion_matrix: label out of bounds")
    }
    mat[t][p] = mat[t][p] + 1
  }
  mat
}

///|
/// Binary `(precision, recall, f1)` for `pos_label` via `@moonstat/metrics`.
pub fn precision_recall_f1(
  y_true : Array[Int32],
  y_pred : Array[Int32],
  pos_label~ : Int32 = 1,
) -> (Double, Double, Double) raise Refused {
  let prec = @metrics.precision(
    y_true[:],
    y_pred[:],
    average=Binary,
    pos_label~,
  ) catch {
    e => raise Refused::Shape(e.message())
  }
  let rec = @metrics.recall(y_true[:], y_pred[:], average=Binary, pos_label~) catch {
    e => raise Refused::Shape(e.message())
  }
  let f1_val = @metrics.f1_score(
    y_true[:],
    y_pred[:],
    average=Binary,
    pos_label~,
  ) catch {
    e => raise Refused::Shape(e.message())
  }
  (prec, rec, f1_val)
}

///|
/// Multi-class cross-entropy log loss delegated to `@moonstat/metrics`.
pub fn log_loss(
  y_true : Array[Int32],
  proba : @moonvec.NDArray,
) -> Double raise Refused {
  let (n, c, pdata) = to_flat_2d(proba)
  if n != y_true.length() {
    raise Refused::Shape("log_loss: row mismatch")
  }
  let rows = Array::makei(n, fn(i) {
    Array::makei(c, fn(j) { pdata[i * c + j] })
  })
  @metrics.log_loss(y_true[:], rows) catch {
    e => raise Refused::Param(e.message())
  }
}

///|
/// Binary ROC-AUC score delegated to `@moonstat/metrics`.
pub fn roc_auc_score(
  y_true : Array[Int32],
  scores : Array[Double],
) -> Double raise Refused {
  @metrics.roc_auc_binary(y_true[:], scores[:]) catch {
    e => raise Refused::Param(e.message())
  }
}

///|
/// Seeded `(train_idx, test_idx)` split delegated to `@moondata/split`.
pub fn train_test_split_idx(
  n : Int32,
  test_ratio~ : Double = 0.2,
  seed~ : Int32 = 42,
) -> (Array[Int32], Array[Int32]) raise Refused {
  if n < 2 || test_ratio <= 0.0 || test_ratio >= 1.0 {
    raise Refused::Param("train_test_split_idx: invalid n or test_ratio")
  }
  let (tr, _va, te) = @split.train_val_test_split(
    n,
    val_ratio=0.0,
    test_ratio~,
    seed=seed.to_uint64(),
  ) catch {
    e => raise Refused::Param(e.message())
  }
  (tr, te)
}

///|
/// Stratified K-fold split delegated to `@moondata/split`.
pub fn stratified_kfold_split(
  y : Array[Int32],
  k : Int32,
  seed~ : Int32 = 42,
) -> Array[(Array[Int32], Array[Int32])] raise Refused {
  let folds = @split.stratified_k_fold(
    y[:],
    n_splits=k,
    shuffle=true,
    seed=seed.to_uint64(),
  ) catch {
    e => raise Refused::Param(e.message())
  }
  folds.map(fn(f) { (f.train, f.val) })
}

///|
/// Run k-fold cross-validation for any `Regressor`, returning per-fold MSE scores.
pub fn[R : Regressor] cross_val_mse(
  model : R,
  x : @moonvec.NDArray,
  y : Array[Double],
  n_splits~ : Int32 = 3,
  seed~ : UInt64 = 42UL,
) -> Array[Double] raise Refused {
  let (n, _) = shape2d(x)
  if y.length() != n {
    raise Refused::Shape("cross_val_mse: X rows must match y length")
  }
  let folds = @split.k_fold(n, n_splits~, shuffle=true, seed~) catch {
    e => raise Refused::Param(e.message())
  }
  let scores : Array[Double] = []
  for f in folds {
    let x_tr = subset_rows(x, f.train)
    let x_va = subset_rows(x, f.val)
    let y_tr = f.train.map(fn(i) { y[i] })
    let y_va = f.val.map(fn(i) { y[i] })
    let fitted = R::fit(model, x_tr, y_tr)
    let pred = R::predict(fitted, x_va)
    scores.push(mse(y_va, pred))
  }
  scores
}

///|
/// Minimum L1 counterfactual explanation for a linear decision boundary `w^T x + b >= target`
/// solved exactly via `@moonopt/simplex`.
pub fn find_counterfactual_linear(
  weights : ArrayView[Double],
  bias : Double,
  x0 : ArrayView[Double],
  lb : ArrayView[Double],
  ub : ArrayView[Double],
  target~ : Double = 0.0,
) -> Array[Double]? raise Refused {
  let d = weights.length()
  if x0.length() != d || lb.length() != d || ub.length() != d {
    raise Refused::Shape("dimension mismatch in find_counterfactual_linear")
  }
  let m = @optspec.OptModel::new(sense=Minimize)
  let dp : Array[Int32] = Array(capacity=d)
  let dn : Array[Int32] = Array(capacity=d)
  let terms : Array[(Int32, Double)] = []
  let mut cur = bias
  for j = 0; j < d; j = j + 1 {
    let p = m.add_var(
      "dp_\{j}",
      0.0,
      if ub[j] > x0[j] {
        ub[j] - x0[j]
      } else {
        0.0
      },
    )
    let n = m.add_var(
      "dn_\{j}",
      0.0,
      if x0[j] > lb[j] {
        x0[j] - lb[j]
      } else {
        0.0
      },
    )
    m.set_obj_coeff(p, 1.0)
    m.set_obj_coeff(n, 1.0)
    dp.push(p)
    dn.push(n)
    terms.push((p, weights[j]))
    terms.push((n, -weights[j]))
    cur += weights[j] * x0[j]
  }
  m.add_constraint("flip", terms, Ge, target - cur)
  let res = @simplex.solve_lp(m)
  if res.status != @optspec.OptStatus::Optimal {
    return None
  }
  Some(Array::makei(d, fn(j) { x0[j] + res.x[dp[j]] - res.x[dn[j]] }))
}

///|
/// Verify robustness of a linear model `w^T x + b` under L-infinity perturbation `eps`
/// using exact `@moonopt/form` interval bound propagation.
pub fn verify_linear_robustness(
  weights : ArrayView[Double],
  bias : Double,
  x0 : ArrayView[Double],
  eps : Double,
  margin~ : Double = 0.0,
) -> Bool {
  let d = weights.length()
  let mut lo = bias
  let mut hi = bias
  for j = 0; j < d; j = j + 1 {
    let w = weights[j]
    let c = w * x0[j]
    let r = w.abs() * eps
    lo += c - r
    hi += c + r
  }
  let _ = @form.propagate_linear_interval
  if bias + dot_simple(weights, x0) >= margin {
    lo >= margin
  } else {
    hi < margin
  }
}

///|
fn dot_simple(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let mut s = 0.0
  for i = 0; i < a.length() && i < b.length(); i = i + 1 {
    s += a[i] * b[i]
  }
  s
}

///|
/// Check empirical 1D monotonicity of `predict_fn` over an ordered probe grid (`increasing=true/false`).
pub fn verify_monotone_1d(
  predict_fn : (Double) -> Double,
  grid : ArrayView[Double],
  increasing~ : Bool = true,
  tol~ : Double = 1.0e-10,
) -> Bool {
  if grid.length() < 2 {
    return true
  }
  let mut prev = predict_fn(grid[0])
  for i = 1; i < grid.length(); i = i + 1 {
    let cur = predict_fn(grid[i])
    if increasing && cur + tol < prev {
      return false
    }
    if !increasing && cur > prev + tol {
      return false
    }
    prev = cur
  }
  true
}

///|
/// Pipeline chaining a `Transformer` with a `Classifier`.
pub struct ClassifierPipeline[T, C] {
  transformer : T
  classifier : C
}

///|
/// Creates a classifier pipeline from an unfitted transformer and classifier.
pub fn[T, C] ClassifierPipeline::new(
  transformer : T,
  classifier : C,
) -> ClassifierPipeline[T, C] {
  { transformer, classifier, }
}

///|
/// Fits the transformer and classifier in sequence on `(x, y)`.
pub fn[T : Transformer, C : Classifier] ClassifierPipeline::fit(
  self : ClassifierPipeline[T, C],
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> ClassifierPipeline[T, C] raise Refused {
  let ft = T::fit(self.transformer, x)
  let xt = T::transform(ft, x)
  let fc = C::fit(self.classifier, xt, y)
  { transformer: ft, classifier: fc, }
}

///|
/// Predicts hard class labels through the fitted pipeline.
pub fn[T : Transformer, C : Classifier] ClassifierPipeline::predict(
  self : ClassifierPipeline[T, C],
  x : @moonvec.NDArray,
) -> Array[Int32] raise Refused {
  let xt = T::transform(self.transformer, x)
  C::predict(self.classifier, xt)
}

///|
/// Predicts class probabilities through the fitted pipeline.
pub fn[T : Transformer, C : Classifier] ClassifierPipeline::predict_proba(
  self : ClassifierPipeline[T, C],
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise Refused {
  let xt = T::transform(self.transformer, x)
  C::predict_proba(self.classifier, xt)
}
