///|
test "docs_quick_tour_pipeline_and_metrics" {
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
  let ridge = @moonml.ridge(alpha=1.0).fit(x, y)
  let pred = ridge.predict(x)
  assert_true(@spec.r2_score(y, pred) > 0.99)
  assert_true(@spec.mse(y, pred) > 0.0)
  assert_true(@spec.mae(y, pred) > 0.0)
  let pipe = @spec.Pipeline::new(
    @moonml.standard_scaler(),
    @moonml.ridge(alpha=1.0),
  ).fit(x, y)
  assert_true(@spec.r2_score(y, pipe.predict(x)) > 0.99)
  let folds = @spec.kfold_split(8, 3, seed=7)
  assert_eq(folds.length(), 3)
  for fold in folds {
    assert_eq(fold.0.length() + fold.1.length(), 8)
  }
}

///|
test "docs_boost_strategies_all_fit" {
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
  let xq = @moonml.matrix([[2.5, 3.5], [7.5, 6.5]])
  for
    strategy in [
      @gbdt.BoostStrategy::Exact,
      @gbdt.BoostStrategy::Histogram,
      @gbdt.BoostStrategy::SecondOrder,
      @gbdt.BoostStrategy::Symmetric,
    ] {
    let model = @gbdt.GBDT::new(
      n_estimators=30,
      learning_rate=0.1,
      max_depth=2,
      strategy~,
    ).fit(x, y)
    assert_true(@spec.r2_score(y, model.predict(x)) > 0.9)
    assert_eq(model.predict(xq).length(), 2)
  }
}

///|
test "docs_knn_cluster_pca_and_ca" {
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
  let xq = @moonml.matrix([[2.5, 3.5], [7.5, 6.5]])
  let flat = @moonml.knn_regressor(k=3).fit(x, y).predict(xq)
  let kd = @neighbors.KNeighborsRegressor::new(
      k=3,
      backend=@neighbors.IndexBackend::KdTree,
    )
    .fit(x, y)
    .predict(xq)
  assert_true((flat[0] - kd[0]).abs() < 1.0e-9)
  assert_true((flat[1] - kd[1]).abs() < 1.0e-9)
  let cx = @moonml.matrix([[-2.0, -1.5], [-1.8, -2.1], [1.5, 1.8], [2.1, 1.4]])
  let cy : Array[Int32] = [0, 0, 1, 1]
  let knn_clf = @neighbors.KNeighborsClassifier::new(k=3)
    .fit(cx, cy)
    .predict(@moonml.matrix([[-1.5, -1.2], [1.6, 1.5]]))
  assert_eq(knn_clf, [0, 1])
  let ux = @moonml.matrix([
    [0.0, 0.1],
    [0.2, -0.1],
    [-0.1, 0.2],
    [0.1, -0.2],
    [5.0, 5.1],
    [5.2, 4.9],
    [4.9, 5.2],
    [5.1, 4.8],
  ])
  let km = @moonml.kmeans(k=2).fit(ux)
  assert_true((km.inertia - 0.3).abs() < 1.0e-6)
  let db = @cluster.DBSCAN::new(eps=1.0, min_samples=2).fit_predict(ux)
  assert_eq(db, [0, 0, 0, 0, 1, 1, 1, 1])
  let pca = @moonml.pca(n_components=1).fit(x)
  assert_true(
    (pca.explained_variance_ratio[0] - 0.9523809523809524).abs() < 1.0e-6,
  )
  let ca = @cluster.ca_step_1d([0, 0, 1, 0, 0], 30)
  assert_eq(ca, [0, 1, 1, 1, 0])
}

///|
test "docs_refused_error_variants" {
  let shape_result : Result[Double, @spec.Refused] = Ok(
    @spec.r2_score([1.0, 2.0], [1.0]),
  ) catch {
    e => Err(e)
  }
  match shape_result {
    Err(@spec.Refused::Shape(msg)) => assert_true(msg.length() > 0)
    _ => assert_true(false)
  }
  let param_result : Result[@linear.Ridge, @spec.Refused] = Ok(
    @moonml.ridge(alpha=-1.0),
  ) catch {
    e => Err(e)
  }
  match param_result {
    Err(@spec.Refused::Param(msg)) => assert_true(msg.length() > 0)
    _ => assert_true(false)
  }
  let not_fitted : Result[Array[Double], @spec.Refused] = Ok(
    @linear.OLS::new().predict(@moonml.matrix([[1.0, 2.0]])),
  ) catch {
    e => Err(e)
  }
  match not_fitted {
    Err(@spec.Refused::NotFitted(_)) => assert_true(true)
    _ => assert_true(false)
  }
  let ragged : Result[@moonvec.NDArray, @spec.Refused] = Ok(
    @moonml.matrix([[1.0, 2.0], [3.0]]),
  ) catch {
    e => Err(e)
  }
  match ragged {
    Err(@spec.Refused::Shape(_)) => assert_true(true)
    _ => assert_true(false)
  }
}
