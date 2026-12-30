///|
test "wave_a1: recipe strict json roundtrip and moonward error class" {
  let df = @col.DataFrame::new([
    @col.Series::from_f64("x1", [1.0, 2.0, 3.0, 4.0]),
    @col.Series::from_f64("x2", [10.0, 20.0, 30.0, 40.0]),
  ])
  let rec = @spec.Recipe::new(target="y", ["x1", "x2"])
  let fitted = rec.fit_frame(df)
  let js = fitted.to_json_str()
  let back = @spec.FittedRecipe::from_json_str(js)
  assert_eq(back == fitted, true)
  let bad = Ok(@spec.FittedRecipe::from_json_str("{not valid json}")) catch {
    e => Err(e)
  }
  assert_true(bad is Err(_))
  let cls = @spec.Refused::Convergence("nope").error_class()
  assert_eq(cls, @spec.Refused::Convergence("").error_class())
  let cls2 = @spec.Refused::Param("bad").error_class()
  assert_eq(cls2, @spec.Refused::Data("").error_class())
}

///|
test "wave_a1: ddm drift detector detects sudden error rate spike" {
  let d = @spec.Ddm::new(min_samples=20, drift_level=2.0)
  let mut saw_before = false
  for _i = 0; _i < 40; _i = _i + 1 {
    if d.update(false) {
      saw_before = true
    }
  }
  assert_true(!saw_before)
  let mut saw_after = false
  for _i = 0; _i < 30; _i = _i + 1 {
    if d.update(true) {
      saw_after = true
    }
  }
  assert_true(saw_after)
}

///|
test "wave_a1: power transformer mle fit and inverse roundtrip" {
  let x = @moonml.matrix([
    [0.5, 1.0],
    [1.5, 2.5],
    [3.0, 5.0],
    [6.0, 9.0],
    [10.0, 15.0],
  ])
  let pt = @preprocess.PowerTransformer::new([]).fit(x)
  let z = pt.transform(x)
  let rec = pt.inverse_transform(z)
  let (_, _, ox) = @spec.to_flat_2d(x)
  let (_, _, rx) = @spec.to_flat_2d(rec)
  for i = 0; i < ox.length(); i = i + 1 {
    assert_true((ox[i] - rx[i]).abs() < 1.0e-7)
  }
  let ma = @spec.Transformer::fit(@preprocess.MaxAbsScaler::new(), x)
  let xm = @spec.Transformer::transform(ma, x)
  let mrec = ma.inverse_transform(xm)
  let (_, _, mx) = @spec.to_flat_2d(mrec)
  for i = 0; i < ox.length(); i = i + 1 {
    assert_true((ox[i] - mx[i]).abs() < 1.0e-10)
  }
  let norm = @spec.Transformer::transform(
    @preprocess.Normalizer::new(kind=@preprocess.NormKind::L2),
    x,
  )
  let (nr, nc, nd) = @spec.to_flat_2d(norm)
  for i = 0; i < nr; i = i + 1 {
    let mut s = 0.0
    for j = 0; j < nc; j = j + 1 {
      s += nd[i * nc + j] * nd[i * nc + j]
    }
    assert_true((s.sqrt() - 1.0).abs() < 1.0e-10)
  }
}

///|
test "wave_a1: simple imputer, var thresh, and binarizer" {
  let nan = 0.0 / 0.0
  let x = @moonml.matrix([[1.0, 5.0], [nan, 5.0], [3.0, 5.0], [5.0, 5.0]])
  let imp = @spec.Transformer::fit(
    @preprocess.SimpleImputer::new(strategy=@preprocess.ImputeStrategy::Mean),
    x,
  )
  let fx = @spec.Transformer::transform(imp, x)
  let (_, _, fd) = @spec.to_flat_2d(fx)
  assert_true((fd[2] - 3.0).abs() < 1.0e-10)
  let vt = @spec.Transformer::fit(@preprocess.VarThresh::new(threshold=0.0), fx)
  let vx = @spec.Transformer::transform(vt, fx)
  assert_eq(vx.shape(), [4, 1])
  let bin = @spec.Transformer::transform(
    @preprocess.Binarizer::new(threshold=2.5),
    vx,
  )
  let (_, _, bd) = @spec.to_flat_2d(bin)
  assert_eq(bd, [0.0, 1.0, 1.0, 1.0])
}

///|
test "wave_a1: sample_weight equivalence, ridge_cv, omp, and aot" {
  let x_dup = @moonml.matrix([[1.0], [2.0], [2.0], [3.0], [4.0]])
  let y_dup = [2.0, 4.0, 4.0, 6.0, 8.0]
  let m_dup = @linear.Ridge::new(alpha=0.1).fit(x_dup, y_dup)
  let x_w = @moonml.matrix([[1.0], [2.0], [3.0], [4.0]])
  let y_w = [2.0, 4.0, 6.0, 8.0]
  let m_w = @linear.Ridge::new(alpha=0.1).fit(
    x_w,
    y_w,
    sample_weight=[1.0, 2.0, 1.0, 1.0][:],
  )
  assert_true((m_dup.coef[0] - m_w.coef[0]).abs() < 1.0e-10)
  assert_true((m_dup.intercept - m_w.intercept).abs() < 1.0e-10)
  let rcv = @linear.RidgeCv::new(alphas=[0.001, 0.1, 1.0], folds=2).fit(
    x_dup, y_dup,
  )
  assert_true(rcv.best_alpha >= 0.001)
  let aot = @spec.AotCompilable::emit_mbt_predict(m_w, "pred_w")
  assert_true(aot.contains("pub fn pred_w"))
  let x_sp = @moonml.matrix([
    [1.0, 0.2, 0.0],
    [2.0, -0.3, 0.1],
    [3.0, 0.1, -0.2],
    [4.0, 0.4, 0.3],
    [5.0, -0.1, 0.2],
    [6.0, 0.2, -0.1],
  ])
  let y_sp = [3.0, 6.0, 9.0, 12.0, 15.0, 18.0]
  let omp = @spec.Regressor::fit(@linear.Omp::new(n_nonzero=1), x_sp, y_sp)
  assert_true((omp.coef[0] - 3.0).abs() < 1.0e-6)
  assert_true(omp.coef[1].abs() < 1.0e-12)
  assert_true(omp.coef[2].abs() < 1.0e-12)
}

///|
test "wave_a1: fairness audit and post-hoc threshold optimization" {
  let y_true = [1, 1, 0, 0, 1, 1, 0, 0]
  let probs = [0.9, 0.8, 0.7, 0.6, 0.45, 0.4, 0.2, 0.1]
  let groups = [0, 0, 0, 0, 1, 1, 1, 1]
  let raw_pred = probs.map(fn(p) { if p >= 0.5 { 1 } else { 0 } })
  let before = @linear.fairness_audit(y_true[:], raw_pred[:], groups[:])
  assert_true(before.demographic_parity_diff > 0.5)
  let thrs = @linear.fair_threshold_optimize(
    y_true[:],
    probs[:],
    groups[:],
    eps=0.1,
  )
  let fair_pred = @linear.apply_group_thresholds(probs[:], groups[:], thrs)
  let after = @linear.fairness_audit(y_true[:], fair_pred[:], groups[:])
  assert_true(after.demographic_parity_diff <= 0.11)
}

///|
test "wave_a1: fisher categorical split and exact tree_shap" {
  let (left, gain) = @gbdt.fisher_cat_split(
    [-5.0, -4.0, 6.0, 5.0][:],
    [1.0, 1.0, 1.0, 1.0][:],
  )
  assert_true(left.length() >= 1 && left.length() < 4)
  assert_true(gain > 10.0)
  let x = @moonml.matrix([
    [0.0, 1.0],
    [1.0, 0.0],
    [2.0, 1.0],
    [3.0, 2.0],
    [4.0, 0.0],
  ])
  let y = [1.0, 2.0, 5.0, 7.0, 6.0]
  let m = @gbdt.GBDT::new(
    n_estimators=6,
    learning_rate=0.3,
    max_depth=2,
    strategy=@gbdt.BoostStrategy::Histogram,
  ).fit(x, y)
  let exp = m.tree_shap(x, feature_names=["a", "b"])
  let preds = m.predict(x)
  assert_eq(exp.feature_names, ["a", "b"])
  assert_true(exp.to_json_str().contains("base_values"))
  for i = 0; i < preds.length(); i = i + 1 {
    let mut sum = exp.base_values[i]
    for v in exp.values[i] {
      sum += v
    }
    assert_true((sum - preds[i]).abs() < 1.0e-8)
  }
}

///|
test "wave_a1: isomap, mondrian conformal, cate learners, and prior tabular" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [1.0, 0.0],
    [2.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [2.0, 1.0],
  ])
  let emb = @cluster.isomap(x, n_components=2, k=2)
  assert_eq(emb.shape(), [6, 2])
  let y_cal = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]
  let p_cal = [1.1, 1.9, 3.2, 12.0, 17.0, 35.0]
  let g_cal = [0, 0, 0, 1, 1, 1]
  let mr = @conformal.MondrianReg::new(alpha=0.2).calibrate(
    y_cal[:],
    p_cal[:],
    g_cal[:],
  )
  let iv = mr.predict_interval([2.0, 20.0][:], [0, 1][:])
  let w0 = iv[0].1 - iv[0].0
  let w1 = iv[1].1 - iv[1].0
  assert_true(w1 > w0)
  let xc = @moonml.matrix([
    [0.0],
    [1.0],
    [2.0],
    [3.0],
    [0.0],
    [1.0],
    [2.0],
    [3.0],
  ])
  let tr = [0, 0, 0, 0, 1, 1, 1, 1]
  let out = [1.0, 3.0, 5.0, 7.0, 4.0, 6.0, 8.0, 10.0]
  let tau_s = @causal.s_learner_cate(
    xc,
    tr,
    out,
    @moonml.matrix([[1.5]]),
    alpha=0.01,
  )
  let tau_x = @causal.x_learner_cate(
    xc,
    tr,
    out,
    @moonml.matrix([[1.5]]),
    alpha=0.01,
  )
  let tau_dr = @causal.dr_learner_cate(
    xc,
    tr,
    out,
    @moonml.matrix([[1.5]]),
    alpha=0.01,
  )
  assert_true((tau_s[0] - 3.0).abs() < 0.2)
  assert_true((tau_x[0] - 3.0).abs() < 0.2)
  assert_true((tau_dr[0] - 3.0).abs() < 0.5)
  let pt = @spec.Regressor::fit(
    @auto.PriorTabular::new(),
    @moonml.matrix([[0.0], [1.0], [2.0], [3.0]]),
    [0.0, 2.0, 4.0, 6.0],
  )
  let pp = @spec.Regressor::predict(pt, @moonml.matrix([[1.0], [2.0]]))
  assert_true((pp[0] - 2.0).abs() < 0.6)
  assert_true((pp[1] - 4.0).abs() < 0.6)
  let cvs = @spec.cross_val_mse(
    @linear.Ridge::new(alpha=0.01),
    @moonml.matrix([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]]),
    [0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
    n_splits=3,
  )
  assert_eq(cvs.length(), 3)
  assert_true(cvs[0] < 0.05)
}
