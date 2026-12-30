///|
test "M12 sparse paths, LassoCv, ElasticNetCv, Lars, BayesRidge, Ard" {
  let x = @spec.matrix_from_rows([
    [1.0, 0.0, 0.2],
    [2.0, 0.0, -0.1],
    [3.0, 0.0, 0.3],
    [4.0, 0.0, -0.2],
    [5.0, 0.0, 0.1],
    [6.0, 0.0, -0.3],
    [7.0, 0.0, 0.2],
    [8.0, 0.0, 0.0],
  ])
  let y = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
  let path = @linear.lasso_path(x, y, [0.01, 0.1, 1.0][:])
  assert_eq(path.length(), 3)

  let lcv = @spec.Regressor::fit(
    @linear.LassoCv::new(alphas=[0.001, 0.01, 0.1], folds=2),
    x,
    y,
  )
  assert_true(@spec.mse(y, @spec.Regressor::predict(lcv, x)) < 0.2)

  let ecv = @spec.Regressor::fit(
    @linear.ElasticNetCv::new(alphas=[0.01, 0.1], l1_ratios=[0.5, 0.9], folds=2),
    x,
    y,
  )
  assert_true(@spec.mse(y, @spec.Regressor::predict(ecv, x)) < 0.5)

  let lars = @spec.Regressor::fit(@linear.Lars::new(n_nonzero=2), x, y)
  assert_true(@spec.mse(y, @spec.Regressor::predict(lars, x)) < 0.5)

  let br = @spec.Regressor::fit(@linear.BayesRidge::new(max_iter=50), x, y)
  let (mu, sd) = br.predict_with_std(x)
  assert_true(@spec.mse(y, mu) < 0.1)
  assert_true(sd[0] > 0.0)

  let ard = @spec.Regressor::fit(@linear.Ard::new(max_iter=50), x, y)
  let (amu, asd) = ard.predict_with_std(x)
  assert_true(@spec.mse(y, amu) < 0.1)
  assert_true(asd[0] > 0.0)
}

///|
test "M14 Lda shrinkage (p > n), Qda, Pls, Cca, GpClf" {
  // High-dimensional p=5 > n=4 test for Ledoit-Wolf shrinkage LDA
  let x_hd = @spec.matrix_from_rows([
    [2.0, 2.0, 0.1, 0.2, 0.0],
    [2.2, 1.8, -0.1, 0.1, 0.1],
    [-2.0, -2.0, 0.0, -0.2, 0.1],
    [-1.8, -2.1, 0.2, -0.1, -0.1],
  ])
  let y_hd = [0, 0, 1, 1]
  let lda = @spec.Classifier::fit(@linear.Lda::new(), x_hd, y_hd)
  assert_eq(@spec.Classifier::predict(lda, x_hd), y_hd)

  let x = @spec.matrix_from_rows([
    [-2.0, -1.5],
    [-1.8, -1.2],
    [-2.2, -1.8],
    [2.0, 1.5],
    [1.8, 1.2],
    [2.2, 1.8],
  ])
  let y = [0, 0, 0, 1, 1, 1]
  let qda = @spec.Classifier::fit(@linear.Qda::new(reg=0.1), x, y)
  assert_eq(@spec.Classifier::predict(qda, x), y)

  let yr = [-3.0, -2.5, -3.5, 3.0, 2.5, 3.5]
  let pls = @spec.Regressor::fit(@linear.Pls::new(n_components=2), x, yr)
  assert_true(@spec.mse(yr, @spec.Regressor::predict(pls, x)) < 0.2)

  let ymat = @spec.matrix_from_rows([
    [-2.0, -1.0],
    [-1.5, -0.8],
    [-2.1, -1.2],
    [2.0, 1.0],
    [1.5, 0.8],
    [2.1, 1.2],
  ])
  let cca = @linear.Cca::new(n_components=1).fit(x, ymat)
  let proj = cca.transform_x(x)
  assert_eq(proj.shape(), [6, 1])

  let gp = @spec.Classifier::fit(@linear.GpClf::new(length_scale=1.5), x, y)
  assert_eq(@spec.Classifier::predict(gp, x), y)
  let gp_p = @spec.Classifier::predict_proba(gp, x)
  assert_eq(gp_p.shape(), [6, 2])
}

///|
test "M31 lle, tsne, and Umap with out-of-sample transform" {
  let x = @spec.matrix_from_rows([
    [0.0, 0.0, 0.0],
    [0.1, 0.0, 0.1],
    [0.0, 0.1, -0.1],
    [0.2, 0.1, 0.0],
    [5.0, 5.0, 5.0],
    [5.1, 5.0, 5.1],
    [5.0, 5.1, 4.9],
    [5.2, 5.1, 5.0],
  ])
  let emb_lle = @cluster.lle(x, n_components=2, k=3)
  assert_eq(emb_lle.shape(), [8, 2])

  let emb_tsne = @cluster.tsne(x, n_components=2, perplexity=3.0, n_iter=60)
  assert_eq(emb_tsne.shape(), [8, 2])

  let (umap, emb_u) = @cluster.Umap::new(
    n_components=2,
    n_neighbors=3,
    n_epochs=60,
  ).fit_transform(x)
  assert_eq(emb_u.shape(), [8, 2])
  let oos = @spec.Transformer::transform(
    umap,
    @spec.matrix_from_rows([[0.05, 0.05, 0.0], [5.05, 5.05, 5.0]]),
  )
  assert_eq(oos.shape(), [2, 2])
}

///|
test "M41 CfoTuner, MotpeTuner, ConstrainedEi, asha_scheduler, fanova" {
  let space = @optspec.SearchSpace::new()
    .add_float("a", -2.0, 2.0)
    .add_float("b", -2.0, 2.0) catch {
      _ => fail("search space failed")
    }
  let obj = fn(p : Map[String, Double]) -> Double {
    let a = p.get("a").unwrap_or(0.0)
    let b = p.get("b").unwrap_or(0.0)
    a * a + 0.1 * b * b
  }
  let t1 = @auto.CfoTuner::new(space).run(8, obj)
  assert_eq(t1.length(), 8)
  let t2 = @auto.MotpeTuner::new(space).run(8, obj)
  assert_eq(t2.length(), 8)
  let t3 = @auto.ConstrainedEi::new(space).run(6, obj)
  assert_eq(t3.length(), 6)
  let imp = @auto.fanova(t1, ["a", "b"], n_bins=2)
  assert_true(imp.length() == 2)
  let asha = @auto.asha_scheduler(min_resource=1.0, max_resource=8.0)
  assert_true(asha.rungs.length() >= 1)
}

///|
test "M59 group_calibration_error, VennAbersCalibrator, fair_threshold_lp" {
  let y_true : Array[Int32] = [0, 0, 1, 1, 0, 0, 1, 1]
  let probs = [0.1, 0.2, 0.8, 0.9, 0.15, 0.3, 0.7, 0.85]
  let groups : Array[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
  let gce = @linear.group_calibration_error(y_true[:], probs[:], groups[:])
  assert_true(gce >= 0.0 && gce < 0.2)

  let va = @linear.VennAbersCalibrator::fit(probs[:], y_true[:])
  let ivs = va.predict_interval([0.2, 0.8][:])
  assert_eq(ivs.length(), 2)
  assert_true(ivs[0].0 <= ivs[0].1)
  let pts = va.predict_proba([0.2, 0.8][:])
  assert_true(pts[1] >= pts[0])

  let thrs = @linear.fair_threshold_lp(y_true[:], probs[:], groups[:], eps=0.1)
  assert_eq(thrs.length(), 2)
  let preds = @linear.apply_group_thresholds(probs[:], groups[:], thrs)
  let rep = @linear.fairness_audit(y_true[:], preds[:], groups[:])
  assert_true(rep.demographic_parity_diff >= 0.0)
}

///|
test "M62 GBDT exact tree_shap_interactions symmetry and axioms" {
  let x = @spec.matrix_from_rows([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
    [0.2, 0.8],
    [0.8, 0.2],
  ])
  let y = [0.0, 0.1, 0.2, 2.0, 0.15, 0.25]
  let m = @gbdt.GBDT::new(
    n_estimators=6,
    learning_rate=0.4,
    max_depth=2,
    strategy=@gbdt.BoostStrategy::Histogram,
  ).fit(x, y)
  let preds = m.predict(x)
  let si = m.tree_shap_interactions(x, feature_names=["a", "b"])
  assert_eq(si.interactions.length(), 6)
  for i = 0; i < 6; i = i + 1 {
    let mat = si.interactions[i]
    let mut grand = si.base_values[i]
    for j = 0; j < 2; j = j + 1 {
      let mut row_s = 0.0
      for k = 0; k < 2; k = k + 1 {
        // Symmetry axiom
        assert_true((mat[j][k] - mat[k][j]).abs() < 1.0e-11)
        row_s += mat[j][k]
      }
      // Row-sum axiom: sum_k Phi[j][k] == phi[j]
      assert_true((row_s - si.values[i][j]).abs() < 1.0e-11)
      grand += row_s
    }
    // Efficiency axiom: base + sum_{j,k} Phi[j][k] == f(x)
    assert_true((grand - preds[i]).abs() < 1.0e-10)
  }
  assert_true(si.to_json_str().contains("\"interactions\""))
}
