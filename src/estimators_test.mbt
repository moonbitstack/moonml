///|
test "SVC linear kernel separates linearly separable points" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.5, 0.2],
    [1.0, 0.5],
    [4.0, 4.0],
    [4.5, 3.8],
    [5.0, 4.5],
  ])
  let y : Array[Int32] = [0, 0, 0, 1, 1, 1]
  let clf = @moonml.svc(c=5.0, kernel=@linear.Kernel::Linear).fit(x, y)
  assert_eq(clf.predict(x), y)
  assert_eq(clf.predict_proba(x).shape(), [6, 2])
}

///|
test "SVC RBF kernel separates nonlinear XOR pattern" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.1, 0.1],
    [2.0, 2.0],
    [2.1, 1.9],
    [0.0, 2.0],
    [0.1, 1.9],
    [2.0, 0.0],
    [1.9, 0.1],
  ])
  let y : Array[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
  let clf = @moonml.svc(c=10.0, kernel=@linear.Kernel::Rbf(1.0)).fit(x, y)
  assert_eq(clf.predict(x), y)
}

///|
test "SVC poly and sigmoid kernels run cleanly" {
  let x = @moonml.matrix([[0.0, 0.0], [1.0, 1.0], [3.0, 0.0], [3.0, 3.0]])
  let y : Array[Int32] = [0, 0, 1, 1]
  let cp = @moonml.svc(c=2.0, kernel=@linear.Kernel::Poly(2, 0.5, 1.0)).fit(
    x, y,
  )
  assert_eq(cp.predict(x).length(), 4)
  let cs = @moonml.svc(c=2.0, kernel=@linear.Kernel::Sigmoid(0.2, 0.0)).fit(
    x, y,
  )
  assert_eq(cs.predict(x).length(), 4)
}

///|
test "SVR RBF kernel fits smooth 1D curve" {
  let x = @moonml.matrix([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
  let y : Array[Double] = [4.0, 1.0, 0.0, 1.0, 4.0]
  let model = @moonml.svr(c=10.0, eps=0.05, kernel=@linear.Kernel::Rbf(0.5)).fit(
    x, y,
  )
  let pred = model.predict(x)
  assert_true(@spec.mse(y, pred) < 0.25)
}

///|
test "SoftmaxRegression multiclass 3-class classification" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.2, 0.1],
    [0.1, 0.3],
    [5.0, 0.0],
    [5.2, 0.2],
    [4.9, -0.1],
    [0.0, 5.0],
    [0.2, 5.1],
    [-0.1, 4.9],
  ])
  let y : Array[Int32] = [0, 0, 0, 1, 1, 1, 2, 2, 2]
  let clf = @moonml.softmax_regression(l2=0.01).fit(x, y)
  assert_eq(clf.predict(x), y)
  let probs = clf.predict_proba(x)
  assert_eq(probs.shape(), [9, 3])
  let pd = probs.to_doubles()
  ml_close(pd[0] + pd[1] + pd[2], 1.0, 1.0e-9)
}

///|
test "RandomForestClassifier Gini criterion" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.5, 0.5],
    [0.2, 0.8],
    [3.0, 3.0],
    [3.5, 2.5],
    [2.8, 3.2],
  ])
  let y : Array[Int32] = [0, 0, 0, 1, 1, 1]
  let rf = @moonml.random_forest_classifier(n_estimators=15, max_depth=4).fit(
    x, y,
  )
  assert_eq(rf.predict(x), y)
  assert_eq(rf.predict_proba(x).shape(), [6, 2])
}

///|
test "RandomForestClassifier Entropy criterion multiclass" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.3, 0.2],
    [4.0, 0.0],
    [4.2, 0.3],
    [0.0, 4.0],
    [0.3, 4.2],
  ])
  let y : Array[Int32] = [0, 0, 1, 1, 2, 2]
  let rf = @tree.RandomForestClassifier::new(
    n_estimators=12,
    max_depth=4,
    criterion=@tree.SplitCriterion::Entropy,
    seed=7,
  ).fit(x, y)
  assert_eq(rf.predict(x), y)
}

///|
test "ExtraTreesClassifier binary fit and predict_proba" {
  let x = @moonml.matrix([
    [-2.0, 0.0],
    [-1.5, 0.5],
    [-1.0, -0.5],
    [1.5, 0.2],
    [2.0, -0.3],
    [2.5, 0.4],
  ])
  let y : Array[Int32] = [0, 0, 0, 1, 1, 1]
  let et = @moonml.extra_trees_classifier(n_estimators=15, max_depth=4).fit(
    x, y,
  )
  assert_eq(et.predict(x), y)
  assert_eq(et.predict_proba(x).shape(), [6, 2])
}

///|
test "GBDTClassifier Exact strategy" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.3, 0.1],
    [0.5, 0.4],
    [3.0, 3.0],
    [3.2, 2.8],
    [2.8, 3.5],
  ])
  let y : Array[Int32] = [0, 0, 0, 1, 1, 1]
  let clf = @gbdt.GBDTClassifier::new(
    n_estimators=15,
    learning_rate=0.3,
    max_depth=2,
    strategy=@gbdt.BoostStrategy::Exact,
  ).fit(x, y)
  assert_eq(clf.predict(x), y)
}

///|
test "GBDTClassifier Histogram strategy" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.3, 0.1],
    [0.5, 0.4],
    [3.0, 3.0],
    [3.2, 2.8],
    [2.8, 3.5],
  ])
  let y : Array[Int32] = [0, 0, 0, 1, 1, 1]
  let clf = @gbdt.GBDTClassifier::new(
    n_estimators=15,
    learning_rate=0.3,
    max_depth=2,
    strategy=@gbdt.BoostStrategy::Histogram,
  ).fit(x, y)
  assert_eq(clf.predict(x), y)
}

///|
test "GBDTClassifier SecondOrder with GOSS sampling" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.2, 0.1],
    [0.4, 0.3],
    [0.6, 0.2],
    [3.0, 3.0],
    [3.2, 2.9],
    [2.9, 3.3],
    [3.5, 3.1],
  ])
  let y : Array[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
  let clf = @gbdt.GBDTClassifier::new(
    n_estimators=15,
    learning_rate=0.3,
    max_depth=2,
    strategy=@gbdt.BoostStrategy::SecondOrder,
    use_goss=true,
    goss_top_rate=0.5,
  ).fit(x, y)
  assert_eq(clf.predict(x), y)
}

///|
test "GBDTClassifier Symmetric oblivious trees" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.3, 0.1],
    [0.5, 0.4],
    [3.0, 3.0],
    [3.2, 2.8],
    [2.8, 3.5],
  ])
  let y : Array[Int32] = [0, 0, 0, 1, 1, 1]
  let clf = @gbdt.GBDTClassifier::new(
    n_estimators=15,
    learning_rate=0.3,
    max_depth=2,
    strategy=@gbdt.BoostStrategy::Symmetric,
  ).fit(x, y)
  assert_eq(clf.predict(x), y)
}

///|
test "KNeighborsClassifier predict_proba and Classifier trait" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.1, 0.1],
    [0.2, 0.0],
    [5.0, 5.0],
    [5.1, 4.9],
    [4.9, 5.2],
  ])
  let y : Array[Int32] = [0, 0, 0, 1, 1, 1]
  let knn = @moonml.knn_classifier(k=3).fit(x, y)
  let p = knn.predict_proba(@moonml.matrix([[0.05, 0.05], [5.0, 5.0]]))
  ml_close(p.to_doubles()[0], 1.0, 1.0e-12)
  ml_close(p.to_doubles()[3], 1.0, 1.0e-12)
}

///|
test "GMM EM clustering, probabilities, BIC and AIC" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.1, 0.2],
    [-0.1, 0.1],
    [0.2, -0.1],
    [6.0, 6.0],
    [6.1, 5.9],
    [5.9, 6.2],
    [6.2, 6.1],
  ])
  let g = @moonml.gmm(n_components=2).fit(x)
  let preds = g.predict(x)
  assert_eq(preds[0], preds[1])
  assert_eq(preds[4], preds[5])
  assert_true(preds[0] != preds[4])
  let p = g.predict_proba(x)
  assert_eq(p.shape(), [8, 2])
  assert_true(g.bic().is_finite() && g.aic().is_finite())
  assert_true(g.aic() < g.bic()) // n=8 > e^2
}

///|
test "AgglomerativeClustering Single, Complete, Average, Ward linkages" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.2, 0.0],
    [0.1, 0.2],
    [5.0, 5.0],
    [5.2, 5.0],
    [5.1, 5.2],
  ])
  let linkages = [
    @cluster.Linkage::Single,
    @cluster.Linkage::Complete,
    @cluster.Linkage::Average,
    @cluster.Linkage::Ward,
  ]
  for lk in linkages {
    let lbls = @moonml.agglomerative(n_clusters=2, linkage=lk).fit_predict(x)
    assert_eq(lbls[0], lbls[1])
    assert_eq(lbls[3], lbls[4])
    assert_true(lbls[0] != lbls[3])
  }
}

///|
test "stratified_kfold_split preserves class balance and train_test_split_idx" {
  let y : Array[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
  let folds = @spec.stratified_kfold_split(y, 2, seed=42)
  assert_eq(folds.length(), 2)
  for f in folds {
    let mut c0 = 0
    let mut c1 = 0
    for idx in f.1 {
      if y[idx] == 0 {
        c0 += 1
      } else {
        c1 += 1
      }
    }
    assert_eq(c0, 2)
    assert_eq(c1, 2)
  }
  let (tr, te) = @spec.train_test_split_idx(10, test_ratio=0.3, seed=7)
  assert_eq(tr.length(), 7)
  assert_eq(te.length(), 3)
}

///|
test "ClassifierPipeline chains StandardScaler and LogisticRegression" {
  let x = @moonml.matrix([
    [-100.0, 0.0],
    [-50.0, 1.0],
    [-80.0, -1.0],
    [100.0, 2.0],
    [60.0, -1.0],
    [90.0, 1.0],
  ])
  let y : Array[Int32] = [0, 0, 0, 1, 1, 1]
  let pipe = @spec.ClassifierPipeline::new(
    @moonml.standard_scaler(),
    @moonml.logistic(c=2.0),
  ).fit(x, y)
  assert_eq(pipe.predict(x), y)
  assert_eq(pipe.predict_proba(x).shape(), [6, 2])
}

///|
test "AutoClassifier selects accurate model over stratified CV DAG" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.2, 0.1],
    [0.1, 0.3],
    [0.4, 0.2],
    [5.0, 5.0],
    [5.2, 4.9],
    [4.9, 5.2],
    [5.4, 5.1],
  ])
  let y : Array[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
  let auto = @moonml.auto_classifier(folds=2).fit(x, y)
  assert_eq(auto.trials.length(), 5)
  assert_true(auto.best_cv_accuracy >= 0.99)
  assert_eq(auto.predict(x), y)
  assert_eq(auto.predict_proba(x).shape(), [8, 2])
}

///|
test "error handling: unfitted models raise Refused::NotFitted" {
  let x = @moonml.matrix([[1.0, 2.0]])
  let mut caught = 0
  try {
    let _ = @moonml.svc().predict(x)
  } catch {
    _ => caught += 1
  }
  try {
    let _ = @moonml.svr().predict(x)
  } catch {
    _ => caught += 1
  }
  try {
    let _ = @moonml.softmax_regression().predict(x)
  } catch {
    _ => caught += 1
  }
  try {
    let _ = @moonml.gaussian_nb().predict(x)
  } catch {
    _ => caught += 1
  }
  try {
    let _ = @moonml.gmm().predict(x)
  } catch {
    _ => caught += 1
  }
  try {
    let _ = @moonml.minmax_scaler().transform(x)
  } catch {
    _ => caught += 1
  }
  assert_eq(caught, 6)
}
