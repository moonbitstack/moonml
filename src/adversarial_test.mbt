///|
test "adversarial: scaler inverse_transform round-trip under 1e-12" {
  let x = @moonml.matrix([
    [-12.5, 100.25, 0.001],
    [3.75, 250.5, 0.004],
    [18.0, 400.75, 0.009],
    [42.25, 900.0, 0.016],
  ])
  let (std_sc, std_tx) = @moonml.standard_scaler().fit_transform(x)
  ml_arr_close(
    std_sc.inverse_transform(std_tx).to_doubles(),
    x.to_doubles(),
    1.0e-12,
  )

  let mm_sc = @moonml.minmax_scaler(min_val=-2.0, max_val=3.0).fit(x)
  let mm_tx = mm_sc.transform(x)
  ml_arr_close(
    mm_sc.inverse_transform(mm_tx).to_doubles(),
    x.to_doubles(),
    1.0e-12,
  )

  let rb_sc = @moonml.robust_scaler().fit(x)
  let rb_tx = rb_sc.transform(x)
  ml_arr_close(
    rb_sc.inverse_transform(rb_tx).to_doubles(),
    x.to_doubles(),
    1.0e-12,
  )
}

///|
test "adversarial: PolynomialFeatures degree=2 without bias and unfitted/mismatch" {
  let x = @moonml.matrix([[2.0, -3.0], [4.0, 5.0]])
  let pf = @moonml.poly_features(degree=2, include_bias=false).fit(x)
  let out = pf.transform(x)
  assert_eq(out.shape(), [2, 5])
  ml_arr_close(
    out.to_doubles(),
    [2.0, -3.0, 4.0, -6.0, 9.0, 4.0, 5.0, 16.0, 20.0, 25.0],
    1.0e-12,
  )

  let unfitted = Ok(@moonml.poly_features(degree=2).transform(x)) catch {
    e => Err(e)
  }
  assert_true(unfitted is Err(_))

  let mismatch = Ok(pf.transform(@moonml.matrix([[1.0, 2.0, 3.0]]))) catch {
    e => Err(e)
  }
  assert_true(mismatch is Err(_))
}

///|
test "adversarial: SVC and SVR fit, predict, and reject invalid inputs" {
  let xc = @moonml.matrix([
    [-2.0, -1.0],
    [-1.5, -2.0],
    [-1.0, -1.2],
    [2.0, 1.5],
    [1.8, 2.2],
    [2.5, 1.0],
  ])
  let yc : Array[Int32] = [0, 0, 0, 1, 1, 1]
  let clf = @moonml.svc(c=5.0, kernel=@linear.Kernel::Rbf(0.5)).fit(xc, yc)
  assert_eq(clf.predict(@moonml.matrix([[-1.6, -1.4], [2.1, 1.6]])), [0, 1])

  let xr = @moonml.matrix([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
  let yr = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]
  let reg = @moonml.svr(c=10.0, eps=0.05, kernel=@linear.Kernel::Linear).fit(
    xr, yr,
  )
  let pred = reg.predict(@moonml.matrix([[2.0], [4.0]]))
  assert_true((pred[0] - 5.0).abs() < 0.5)
  assert_true((pred[1] - 9.0).abs() < 0.5)

  let bad_svr = Ok(@moonml.svr(c=-1.0)) catch { e => Err(e) }
  assert_true(bad_svr is Err(_))

  let unfitted_svc = Ok(@moonml.svc(c=1.0).predict(xc)) catch { e => Err(e) }
  assert_true(unfitted_svc is Err(_))

  let unfitted_svr = Ok(@moonml.svr(c=1.0).predict(xr)) catch { e => Err(e) }
  assert_true(unfitted_svr is Err(_))

  let mismatch_svr = Ok(reg.predict(@moonml.matrix([[1.0, 2.0]]))) catch {
    e => Err(e)
  }
  assert_true(mismatch_svr is Err(_))
}

///|
test "adversarial: AgglomerativeClustering linkages and GMM unfitted/BIC" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.1, 0.2],
    [0.2, -0.1],
    [6.0, 6.0],
    [6.2, 5.9],
    [5.9, 6.1],
  ])
  for
    lk in [
      @cluster.Linkage::Single,
      @cluster.Linkage::Complete,
      @cluster.Linkage::Average,
      @cluster.Linkage::Ward,
    ] {
    let labels = @moonml.agglomerative(n_clusters=2, linkage=lk).fit_predict(x)
    assert_eq(labels.length(), 6)
    assert_true(@cluster.silhouette_score(x, labels) > 0.9)
  }
  let g = @moonml.gmm(n_components=2).fit(x)
  assert_true(g.bic().is_finite())
  let unfitted_gmm = Ok(@moonml.gmm(n_components=2).predict(x)) catch {
    e => Err(e)
  }
  assert_true(unfitted_gmm is Err(_))
}

///|
test "adversarial: Pipeline, search, and AutoML round-trip and Refused guards" {
  let x = @moonml.matrix([
    [0.0, 1.0],
    [1.0, 2.0],
    [2.0, 3.0],
    [3.0, 4.0],
    [4.0, 5.0],
    [5.0, 6.0],
    [6.0, 7.0],
    [7.0, 8.0],
  ])
  let y = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]
  let pipe = @spec.Pipeline::new(
    @moonml.standard_scaler(),
    @moonml.ridge(alpha=0.05),
  ).fit(x, y)
  assert_true(@spec.r2_score(y, pipe.predict(x)) > 0.999)

  let pipe_mismatch = Ok(pipe.predict(@moonml.matrix([[1.0]]))) catch {
    e => Err(e)
  }
  assert_true(pipe_mismatch is Err(_))

  let gs = @auto.grid_search(5, 2, fn(idx, budget) {
    let d = (idx - 3).to_double()
    d * d + 1.0 / budget.to_double()
  })
  assert_eq(gs.best_idx, 3)
  assert_eq(gs.evaluated_budget, 10)

  let tuned = @auto.tune_ridge_cfo(x, y, folds=2, max_trials=6)
  assert_true(tuned.best_alpha > 0.0)
  assert_true(tuned.best_cv_mse.is_finite())

  let areg = @moonml.auto_regressor(folds=2).fit(x, y)
  assert_true(areg.trials.length() > 0)
  assert_eq(areg.predict(@moonml.matrix([[2.0, 3.0]])).length(), 1)

  let yc : Array[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
  let aclf = @moonml.auto_classifier(folds=2).fit(x, yc)
  assert_true(aclf.trials.length() > 0)
  assert_eq(aclf.predict(@moonml.matrix([[0.5, 1.5], [6.5, 7.5]])), [0, 1])

  let unfitted_reg = Ok(@moonml.auto_regressor(folds=2).predict(x)) catch {
    e => Err(e)
  }
  assert_true(unfitted_reg is Err(_))

  let unfitted_clf = Ok(@moonml.auto_classifier(folds=2).predict(x)) catch {
    e => Err(e)
  }
  assert_true(unfitted_clf is Err(_))

  let unfitted_std = Ok(@moonml.standard_scaler().inverse_transform(x)) catch {
    e => Err(e)
  }
  assert_true(unfitted_std is Err(_))

  let unfitted_mm = Ok(@moonml.minmax_scaler().inverse_transform(x)) catch {
    e => Err(e)
  }
  assert_true(unfitted_mm is Err(_))

  let unfitted_rb = Ok(@moonml.robust_scaler().inverse_transform(x)) catch {
    e => Err(e)
  }
  assert_true(unfitted_rb is Err(_))
}
