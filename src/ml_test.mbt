///|
test "sklearn_linear_ridge_lasso_parity" {
  let x = @moonml.matrix([
    [1.0, 2.0],
    [2.0, 1.0],
    [3.0, 4.0],
    [4.0, 3.0],
    [5.0, 6.0],
    [6.0, 5.0],
    [7.0, 8.0],
    [8.0, 7.0],
  ])
  let y : Array[Double] = [5.2, 4.9, 11.1, 10.8, 17.3, 16.9, 23.0, 22.8]
  let xt = @moonml.matrix([[2.5, 3.5], [7.5, 6.5]])

  let ols_pred = @linear.OLS::new().fit(x, y).predict(xt)
  assert_true((ols_pred[0] - 9.6725).abs() < 1.0e-6)
  assert_true((ols_pred[1] - 21.3125).abs() < 1.0e-6)

  let ridge_pred = @moonml.ridge(alpha=1.0).fit(x, y).predict(xt)
  assert_true((ridge_pred[0] - 9.697777777777775).abs() < 1.0e-6)
  assert_true((ridge_pred[1] - 21.25037037037037).abs() < 1.0e-6)

  let lasso_pred = @moonml.lasso(alpha=0.1).fit(x, y).predict(xt)
  assert_true((lasso_pred[0] - 9.702499999338842).abs() < 1.0e-5)
  assert_true((lasso_pred[1] - 21.262500000718653).abs() < 1.0e-5)

  let enet_pred = @linear.ElasticNet::new(alpha=0.1, l1_ratio=0.5)
    .fit(x, y)
    .predict(xt)
  assert_true(enet_pred[0] > 9.0 && enet_pred[1] > 20.0)
}

///|
test "sklearn_logistic_parity" {
  let x = @moonml.matrix([
    [-2.0, -1.5],
    [-1.8, -2.1],
    [-1.2, -0.8],
    [-0.9, -1.3],
    [1.5, 1.8],
    [2.1, 1.4],
    [1.1, 0.9],
    [1.7, 2.2],
  ])
  let y : Array[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
  let xt = @moonml.matrix([[-1.5, -1.2], [1.6, 1.5]])
  let clf = @moonml.logistic(c=10.0).fit(x, y)
  let pred = clf.predict(xt)
  assert_eq(pred, [0, 1])
  let proba = clf.predict_proba(xt)
  assert_true((proba.get(0, 0) - 0.9878223921936801).abs() < 1.0e-4)
  assert_true((proba.get(1, 1) - 0.9900342806062463).abs() < 1.0e-4)
}

///|
test "trees_gbdt_and_mlp" {
  let x = @moonml.matrix([
    [1.0, 2.0],
    [2.0, 1.0],
    [3.0, 4.0],
    [4.0, 3.0],
    [5.0, 6.0],
    [6.0, 5.0],
    [7.0, 8.0],
    [8.0, 7.0],
  ])
  let y : Array[Double] = [5.2, 4.9, 11.1, 10.8, 17.3, 16.9, 23.0, 22.8]
  let xt = @moonml.matrix([[2.5, 3.5], [7.5, 6.5]])

  let dt_fit = @moonml.decision_tree(max_depth=3).fit(x, y)
  assert_true(@spec.r2_score(y, dt_fit.predict(x)) > 0.99)
  let dt = dt_fit.predict(xt)
  assert_true(dt[0] >= 4.9 && dt[0] <= 11.2)
  assert_true(dt[1] >= 16.8 && dt[1] <= 23.1)

  let rf = @tree.RandomForestRegressor::new(n_estimators=10, max_depth=3)
    .fit(x, y)
    .predict(x)
  assert_true(@spec.r2_score(y, rf) > 0.9)

  let et = @tree.ExtraTreesRegressor::new(n_estimators=10, max_depth=3)
    .fit(x, y)
    .predict(x)
  assert_true(@spec.r2_score(y, et) > 0.9)

  let gb_fit = @moonml.gbdt(n_estimators=20, learning_rate=0.1, max_depth=2).fit(
    x, y,
  )
  assert_true(@spec.r2_score(y, gb_fit.predict(x)) > 0.9)
  let gb = gb_fit.predict(xt)
  assert_true(gb[0] >= 5.0 && gb[0] <= 11.5)
  assert_true(gb[1] >= 17.0 && gb[1] <= 23.0)

  let gb2 = @gbdt.GBDT::new(
    n_estimators=20,
    learning_rate=0.1,
    max_depth=2,
    strategy=@gbdt.BoostStrategy::SecondOrder,
  ).fit(x, y)
  assert_true(@spec.r2_score(y, gb2.predict(x)) > 0.9)

  let gb_hist = @gbdt.GBDT::new(
    n_estimators=25,
    learning_rate=0.15,
    max_depth=2,
    strategy=@gbdt.BoostStrategy::Histogram,
  ).fit(x, y)
  assert_true(@spec.r2_score(y, gb_hist.predict(x)) > 0.85)

  let gb_sym = @gbdt.GBDT::new(
    n_estimators=25,
    learning_rate=0.15,
    max_depth=2,
    strategy=@gbdt.BoostStrategy::Symmetric,
  ).fit(x, y)
  assert_true(@spec.r2_score(y, gb_sym.predict(x)) > 0.85)

  let dt_clf = @tree.DecisionTreeClassifier::new(max_depth=3).fit(
    @moonml.matrix([[-2.0, -1.5], [-1.8, -2.1], [1.5, 1.8], [2.1, 1.4]]),
    [0, 0, 1, 1],
  )
  assert_eq(dt_clf.predict(@moonml.matrix([[-1.5, -1.2], [1.6, 1.5]])), [0, 1])

  let pipe = @spec.Pipeline::new(
    @spec.StandardScaler::new(),
    @moonml.ridge(alpha=1.0),
  ).fit(x, y)
  assert_true(@spec.r2_score(y, pipe.predict(x)) > 0.95)

  let (_, xs) = @spec.StandardScaler::new().fit_transform(x)
  let mlp = @linear.ShallowMLP::new(hidden=6, lr=0.05, epochs=400).fit(xs, y)
  assert_true(@spec.r2_score(y, mlp.predict(xs)) > 0.95)
}

///|
test "neighbors_moonvec_index_parity" {
  let x = @moonml.matrix([
    [1.0, 2.0],
    [2.0, 1.0],
    [3.0, 4.0],
    [4.0, 3.0],
    [5.0, 6.0],
    [6.0, 5.0],
    [7.0, 8.0],
    [8.0, 7.0],
  ])
  let y : Array[Double] = [5.2, 4.9, 11.1, 10.8, 17.3, 16.9, 23.0, 22.8]
  let xt = @moonml.matrix([[2.5, 3.5], [7.5, 6.5]])

  let knn_flat = @moonml.knn_regressor(k=3).fit(x, y).predict(xt)
  assert_true((knn_flat[0] - 9.033333333333333).abs() < 1.0e-6)
  assert_true((knn_flat[1] - 20.9).abs() < 1.0e-6)

  let knn_kd = @neighbors.KNeighborsRegressor::new(
      k=3,
      backend=@neighbors.IndexBackend::KdTree,
      metric=@index.Metric::L2,
    )
    .fit(x, y)
    .predict(xt)
  assert_true((knn_kd[0] - 9.033333333333333).abs() < 1.0e-6)

  let xc = @moonml.matrix([
    [-2.0, -1.5],
    [-1.8, -2.1],
    [-1.2, -0.8],
    [-0.9, -1.3],
    [1.5, 1.8],
    [2.1, 1.4],
    [1.1, 0.9],
    [1.7, 2.2],
  ])
  let yc : Array[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
  let knn_c = @neighbors.KNeighborsClassifier::new(
      k=3,
      backend=@neighbors.IndexBackend::Hnsw,
    )
    .fit(xc, yc)
    .predict(@moonml.matrix([[-1.5, -1.2], [1.6, 1.5]]))
  assert_eq(knn_c, [0, 1])
}

///|
test "cluster_pca_scaler_and_automl" {
  let x_clu = @moonml.matrix([
    [0.0, 0.1],
    [0.2, -0.1],
    [-0.1, 0.2],
    [0.1, -0.2],
    [5.0, 5.1],
    [5.2, 4.9],
    [4.9, 5.2],
    [5.1, 4.8],
  ])
  let km = @moonml.kmeans(k=2).fit(x_clu)
  assert_true((km.inertia - 0.3).abs() < 1.0e-6)
  for i = 0; i < 4; i = i + 1 {
    assert_eq(km.labels[i], km.labels[0])
    assert_eq(km.labels[4 + i], km.labels[4])
  }
  assert_true(km.labels[0] != km.labels[4])

  let db = @cluster.DBSCAN::new(eps=1.0, min_samples=2).fit_predict(x_clu)
  assert_eq(db, [0, 0, 0, 0, 1, 1, 1, 1])

  let x_reg = @moonml.matrix([
    [1.0, 2.0],
    [2.0, 1.0],
    [3.0, 4.0],
    [4.0, 3.0],
    [5.0, 6.0],
    [6.0, 5.0],
    [7.0, 8.0],
    [8.0, 7.0],
  ])
  let pca = @moonml.pca(n_components=1).fit(x_reg)
  assert_true(
    (pca.explained_variance_ratio[0] - 0.9523809523809524).abs() < 1.0e-6,
  )
  let proj = pca.transform(x_reg)
  assert_eq(proj.rows, 8)
  assert_eq(proj.cols, 1)

  let sc = @spec.StandardScaler::new().fit(x_reg)
  assert_true((sc.mean[0] - 4.5).abs() < 1.0e-9)
  assert_true((sc.scale[0] - 2.29128784747792).abs() < 1.0e-9)

  let y_reg : Array[Double] = [5.2, 4.9, 11.1, 10.8, 17.3, 16.9, 23.0, 22.8]
  let auto = @moonml.auto_regressor(folds=3).fit(x_reg, y_reg)
  assert_true(auto.best_cv_mse < 0.2)
  assert_true(auto.trials.length() == 5)

  let ca = @cluster.ca_step_1d([0, 0, 1, 0, 0], 30)
  assert_eq(ca, [0, 1, 1, 1, 0])

  let df = @col.DataFrame::new([
    @col.Series::from_f64("a", [1.0, 2.0]),
    @col.Series::from_f64("b", [3.0, 4.0]),
  ])
  let m_df = @spec.Matrix::from_dataframe(df, ["a", "b"])
  assert_eq(m_df.rows, 2)
  assert_eq(m_df.cols, 2)
  assert_true((m_df.get(1, 1) - 4.0).abs() < 1.0e-12)
}
