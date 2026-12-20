///|
test "Recipe FittedRecipe, FrameTransform, AotCompilable, drift detectors, and XAI" {
  let df = @col.DataFrame::new([
    @col.Series::from_f64("a", [1.0, 2.0, 3.0, 4.0]),
    @col.Series::from_f64("b", [10.0, 20.0, 30.0, 40.0]),
  ])
  let rec = @spec.Recipe::new(target="y", ["a", "b"])
  let fitted = rec.fit_frame(df)
  let out = fitted.apply_frame(df)
  assert_eq(out.height(), 4)
  let src = @spec.AotCompilable::emit_mbt_predict(fitted, "scale_row")
  assert_true(src.contains("pub fn scale_row"))

  let (thr, best_f1) = @spec.tune_binary_threshold(
    [0, 0, 1, 1][:],
    [0.1, 0.2, 0.8, 0.9][:],
  )
  assert_true(best_f1 > 0.99 && thr > 0.1 && thr < 0.9)

  let adwin = @spec.Adwin::new(delta=0.1)
  let mut saw_drift = false
  for _i = 0; _i < 15; _i = _i + 1 {
    let _ = adwin.update(0.0)
  }
  for _i = 0; _i < 15; _i = _i + 1 {
    if adwin.update(10.0) {
      saw_drift = true
    }
  }
  assert_true(saw_drift)

  let phi = @spec.linear_shap([2.0, -3.0][:], [4.0, 1.0][:], [1.0, 2.0][:])
  assert_true((phi[0] - 6.0).abs() < 1.0e-12)
  assert_true((phi[1] - 3.0).abs() < 1.0e-12)

  let cf = @spec.find_counterfactual_linear(
    [1.0, 1.0][:],
    0.0,
    [0.0, 0.0][:],
    [-5.0, -5.0][:],
    [5.0, 5.0][:],
    target=2.0,
  )
  assert_true(cf is Some(_))
  assert_true(
    @spec.verify_linear_robustness([1.0, 1.0][:], 0.0, [2.0, 2.0][:], 0.5),
  )
  assert_true(
    @spec.verify_monotone_1d(fn(x) { 2.0 * x + 1.0 }, [0.0, 1.0, 2.0][:]),
  )
}

///|
test "neighbors, preprocess, linear GP/Tweedie/Quantile/PAVA, tree, GBDT TreeSHAP, cluster CA" {
  let x = @spec.matrix_from_rows([
    [0.0, 0.0],
    [0.1, 0.0],
    [0.0, 0.1],
    [5.0, 5.0],
  ])
  let g = @neighbors.knn_graph(x, k=2)
  assert_eq(g.n, 4)
  assert_eq(g.k, 2)
  let lof = @neighbors.local_outlier_factor(x, k=2)
  assert_true(lof[3] > lof[0])
  let kde = @neighbors.KernelDensity::fit(x, bandwidth=1.0)
  let ls = kde.score_samples(
    @spec.matrix_from_rows([[0.05, 0.05], [10.0, 10.0]]),
  )
  assert_true(ls[0] > ls[1])

  let pt = @preprocess.PowerTransformer::new([0.5, 0.5])
  let ptx = pt.transform(x)
  assert_eq(ptx.shape(), [4, 2])
  let enc = @preprocess.OrderedTargetStats::new(prior=0.5, smoothing=1.0).fit_transform_ordered(
    [0, 0, 1, 1][:],
    [0.0, 1.0, 1.0, 0.0][:],
  )
  assert_eq(enc.length(), 4)
  let (sx, sy) = @preprocess.smote(
    x,
    [0, 0, 1, 1],
    minority_class=1,
    n_synthetic=2,
    k=1,
  )
  assert_eq(sy.length(), 6)
  assert_eq(sx.shape(), [6, 2])

  let iso = @linear.IsotonicRegression::new().fit(
    [0.0, 1.0, 2.0, 3.0][:],
    [0.1, 0.9, 0.4, 1.0][:],
  )
  let ip = iso.predict([0.0, 1.0, 2.0, 3.0][:])
  assert_true(ip[0] <= ip[1] && ip[1] <= ip[2] && ip[2] <= ip[3])

  let gp = @spec.Regressor::fit(
    @linear.GaussianProcessRegressor::new(length_scale=1.0),
    @spec.matrix_from_rows([[0.0], [1.0], [2.0]]),
    [0.0, 1.0, 4.0],
  )
  let gpp = @spec.Regressor::predict(gp, @spec.matrix_from_rows([[1.0]]))
  assert_true((gpp[0] - 1.0).abs() < 1.0e-2)

  let qr = @spec.Regressor::fit(
    @linear.QuantileRegressor::new(quantile=0.5),
    @spec.matrix_from_rows([[0.0], [1.0], [2.0], [3.0]]),
    [1.0, 3.0, 5.0, 7.0],
  )
  let qrp = @spec.Regressor::predict(qr, @spec.matrix_from_rows([[4.0]]))
  assert_true((qrp[0] - 9.0).abs() < 1.0e-3)

  let tw = @spec.Regressor::fit(
    @linear.TweedieRegressor::new(var_power=1.5),
    @spec.matrix_from_rows([[0.0], [1.0], [2.0], [3.0], [4.0]]),
    [0.0, 1.2, 2.8, 5.5, 11.0],
  )
  let twp = @spec.Regressor::predict(tw, @spec.matrix_from_rows([[4.0]]))
  assert_true(twp[0] > 5.0)

  let rf = @tree.RandomForestRegressor::new(n_estimators=6, max_depth=3)
  let rf_fit = @spec.Regressor::fit(
    rf,
    @spec.matrix_from_rows([[0.0], [1.0], [2.0], [3.0]]),
    [0.0, 2.0, 4.0, 6.0],
  )
  let (rmu, _) = @bo.Surrogate::predict(rf_fit, [1.5][:])
  assert_true(rmu >= 0.0 && rmu <= 6.0)

  let isf = @tree.IsolationForest::new(n_trees=16, max_depth=4).fit(x)
  let anom = isf.anomaly_scores(x)
  assert_true(anom[3] > anom[0])

  // GBDT exact TreeSHAP additivity
  let gx = @spec.matrix_from_rows([
    [0.0, 1.0],
    [1.0, 0.0],
    [2.0, 3.0],
    [3.0, 2.0],
    [4.0, 4.0],
    [5.0, 1.0],
  ])
  let gy : Array[Double] = [1.0, 2.0, 5.0, 6.0, 9.0, 8.0]
  let gm = @spec.Regressor::fit(
    @gbdt.GBDT::new(
      n_estimators=8,
      learning_rate=0.2,
      max_depth=2,
      strategy=@gbdt.BoostStrategy::Histogram,
    ),
    gx,
    gy,
  )
  let preds = @spec.Regressor::predict(gm, gx)
  let (bases, contribs) = gm.predict_contrib(gx)
  for i = 0; i < preds.length(); i = i + 1 {
    let sum_phi = bases[i] + contribs[i][0] + contribs[i][1]
    assert_true((sum_phi - preds[i]).abs() < 1.0e-10)
  }
  assert_eq(gm.apply_leaves(gx).length(), 6)

  // Game of Life glider translates (+1, +1) after 4 steps
  let mut grid : Array[Array[Bool]] = Array::makei(8, fn(_r) {
    Array::make(8, false)
  })
  grid[1][2] = true
  grid[2][3] = true
  grid[3][1] = true
  grid[3][2] = true
  grid[3][3] = true
  for _s = 0; _s < 4; _s = _s + 1 {
    grid = @cluster.ca_step_2d(grid)
  }
  assert_true(
    grid[2][3] && grid[3][4] && grid[4][2] && grid[4][3] && grid[4][4],
  )
}

///|
test "conformal coverage, survival Cox/KM, causal DoubleML, and auto Caruana/TPE" {
  let y_cal : Array[Double] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
  ]
  let p_cal : Array[Double] = [1.1, 1.9, 3.2, 3.8, 5.1, 5.9, 7.2, 7.8, 9.1, 9.9]
  let sc = @conformal.SplitConformalRegressor::new(alpha=0.2).calibrate(
    y_cal[:],
    p_cal[:],
  )
  let ivs = sc.predict_interval(p_cal[:])
  assert_true(@conformal.empirical_coverage(y_cal[:], ivs) >= 0.8)

  let aci = @conformal.AdaptiveConformalInference::new(
    target_alpha=0.1,
    gamma=0.05,
  )
  let a1 = aci.update(false)
  assert_true(a1 < 0.1)

  let sx = @spec.matrix_from_rows([
    [0.0],
    [0.0],
    [0.0],
    [0.0],
    [1.0],
    [1.0],
    [1.0],
    [1.0],
  ])
  let st : Array[Double] = [10.0, 12.0, 15.0, 18.0, 2.0, 3.0, 4.0, 5.0]
  let se : Array[Bool] = [true, true, false, true, true, true, true, true]
  let cox = @survival.fit_cox(sx, st[:], se[:])
  assert_true(cox.params[0] > 0.0)
  let km = @survival.fit_kaplan_meier(st[:], se[:])
  assert_true(km.survival.length() > 0)

  // Confounded linear causal model: y = 3.0 * t + 2.0 * x, t = 0.8 * x + noise
  let cx_rows : Array[Array[Double]] = []
  let ct : Array[Double] = []
  let cy : Array[Double] = []
  for i = 0; i < 20; i = i + 1 {
    let xv = i.to_double() * 0.2
    let noise = if i % 2 == 0 { 0.5 } else { -0.5 }
    let tv = 0.8 * xv + noise
    let yv = 3.0 * tv + 2.0 * xv
    cx_rows.push([xv])
    ct.push(tv)
    cy.push(yv)
  }
  let dml = @causal.double_ml_plr(
    @spec.matrix_from_rows(cx_rows),
    ct,
    cy,
    n_splits=4,
    alpha=0.01,
  )
  assert_true((dml.ate - 3.0).abs() < 0.25)

  let yv : Array[Double] = [1.0, 2.0, 3.0, 4.0]
  let w = @auto.caruana_ensemble_weights(
    [[0.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]],
    yv,
    n_steps=10,
  )
  assert_true(w[1] > 0.9)
  let (best_a, _, imp) = @auto.tune_ridge_tpe(
    @spec.matrix_from_rows(cx_rows),
    cy,
    folds=2,
    n_trials=6,
  )
  assert_true(best_a > 0.0 && imp.contains("alpha"))
}

///|
test "EFB coloring, HDBSCAN mutual-reachability MST, MlConfig merge, and typed moonast emit" {
  // Cols 0 & 1 are mutually exclusive (never both nonzero); col 2 conflicts with both
  let ex = @spec.matrix_from_rows([
    [1.0, 0.0, 2.0],
    [2.0, 0.0, 1.0],
    [0.0, 3.0, 1.0],
    [0.0, 4.0, 2.0],
  ])
  let bundles = @gbdt.efb_bundle_features(ex, max_conflict_rate=0.0)
  assert_eq(bundles.length(), 2)
  let mut bundled_01 = false
  for b in bundles {
    if b.features.contains(0) && b.features.contains(1) {
      bundled_01 = true
      assert_true(b.offsets[1] > b.offsets[0])
    }
  }
  assert_true(bundled_01)

  // HDBSCAN mutual-reachability MST separates two tight 2D clusters
  let hx = @spec.matrix_from_rows([
    [0.0, 0.0],
    [0.1, 0.0],
    [0.0, 0.1],
    [10.0, 10.0],
    [10.1, 10.0],
    [10.0, 10.1],
  ])
  let mst = @cluster.hdbscan_mst(hx, min_samples=2)
  assert_eq(mst.edges.length(), 5)
  assert_true(mst.total_weight > 10.0)
  let labels = @cluster.hdbscan_cut_clusters(
    mst,
    6,
    min_cluster_size=2,
    max_edge_weight=2.0,
  )
  assert_eq(labels[0], labels[1])
  assert_eq(labels[1], labels[2])
  assert_eq(labels[3], labels[4])
  assert_eq(labels[4], labels[5])
  assert_true(labels[0] != labels[3])

  // moonknob MlConfig schema and priority merging
  let schema = @spec.MlConfig::schema()
  assert_true(schema.contains("learning_rate"))
  assert_eq(schema["learning_rate"].type_name, "Double")
  let base = @spec.MlConfig::defaults()
  let over : @spec.MlConfig = {
    max_iter: 250,
    tol: 1.0e-5,
    learning_rate: 0.05,
    reg_lambda: 2.0,
    seed: 99,
    extra: Map([("subsample", 0.8)]),
  }
  let m_extra = @spec.MlConfig::merge(base, over, wins=@moonknob.Wins::Extra)
  assert_eq(m_extra.max_iter, 250)
  assert_eq(m_extra.seed, 99)
  assert_eq(m_extra.extra.get("subsample"), Some(0.8))
  let m_base = @spec.MlConfig::merge(base, over, wins=@moonknob.Wins::Base)
  assert_eq(m_base.max_iter, 100)
  assert_eq(m_base.seed, 42)
  let mut clash_seen = false
  let _ = @spec.MlConfig::merge(
    base,
    over,
    wins=@moonknob.Wins::Extra,
    on_clash=@moonknob.OnClash::Handle(fn(c) {
      clash_seen = c.names.contains("max_iter")
      c.merged
    }),
  )
  assert_true(clash_seen)

  // moonast typed AOT codegen
  let code = @spec.emit_typed_moonbit_fn("predict_lin", "x[0] * 2.0 + 1.0")
  assert_true(code.contains("pub fn predict_lin"))
  assert_true(code.contains("ArrayView[Double]"))
  let mut rejected = false
  let _ = @spec.emit_typed_moonbit_fn("123bad", "x[0]") catch {
    @spec.Refused::Param(_) => {
      rejected = true
      ""
    }
    _ => ""
  }
  assert_true(rejected)
  let fallback = @spec.to_moonbit_source("score", "x[0] + x[1]")
  assert_true(fallback.contains("pub fn score"))
  let commented = @spec.to_moonbit_source(
    "dfs_score", "  // SUM(orders.total)\n  x[0]",
  )
  assert_true(commented.contains("pub fn dfs_score"))
  assert_true(commented.contains("SUM(orders.total)"))
}
