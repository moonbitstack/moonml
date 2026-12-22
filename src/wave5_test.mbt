// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn ml_approx(a : Double, b : Double, tol~ : Double = 1.0e-4) -> Bool {
  (a - b).abs() <= tol
}

///|
test "Wave5 moonml: search, outlier, metric, sketch, cat, factor, calib, shap, forecast, smote, surv, uplift, clf, stream" {
  // Auto searchers: grid, random, halving, CFO
  let sr_grid = @auto.grid_search(5, 10, (i, _b) => {
    (i - 3).to_double() * (i - 3).to_double()
  })
  assert_eq(sr_grid.best_idx, 3)
  let sr_rand = @auto.random_search(5, 3, 10, (i, _b) => i.to_double())
  assert_true(sr_rand.evaluated_budget == 30)
  let sr_halv = @auto.halving_search(8, 1, 8, eta=2, (i, _b) => {
    (i - 5).to_double() * (i - 5).to_double()
  })
  assert_true(sr_halv.best_idx == 5 && sr_halv.evaluated_budget < 8 * 8)
  let (cx, cy) = @auto.cfo_search([2.0], step_init=1.0, max_evals=24, xs => {
    (xs[0] - 0.5) * (xs[0] - 0.5)
  })
  assert_true(cy < 0.05 && (cx[0] - 0.5).abs() < 0.25)

  // Cluster outliers & metrics
  let x_out = @spec.from_flat_2d(6, 2, [
    0.0, 0.0, 0.1, -0.1, -0.1, 0.1, 0.05, 0.05, -0.05, -0.05, 10.0, 10.0,
  ])
  let escores = @cluster.EllipticEnv::fit(x_out).score_samples(x_out)
  assert_true(escores[5] > escores[0] * 10.0)
  let ecod_s = @cluster.Ecod::fit(x_out).score_samples(x_out)
  assert_true(ecod_s[5] > ecod_s[0])
  let copod_s = @cluster.Copod::fit(x_out).score_samples(x_out)
  assert_true(copod_s[5] > copod_s[0])
  assert_true(ml_approx(@cluster.ari([0, 0, 1, 1], [1, 1, 0, 0]), 1.0))
  assert_true(ml_approx(@cluster.nmi([0, 0, 1, 1], [1, 1, 0, 0]), 1.0))
  assert_true(ml_approx(@cluster.v_measure([0, 0, 1, 1], [1, 1, 0, 0]), 1.0))
  let x_sep = @spec.from_flat_2d(4, 1, [0.0, 0.1, 10.0, 10.1])
  assert_true(@cluster.calinski_harabasz(x_sep, [0, 0, 1, 1]) > 100.0)
  assert_true(@cluster.davies_bouldin(x_sep, [0, 0, 1, 1]) < 0.05)

  // GBDT weighted sketch, monotone stump, DART, ObliviousTree
  let cuts = @gbdt.weighted_sketch(
    [1.0, 2.0, 3.0, 4.0],
    [1.0, 1.0, 1.0, 1.0],
    max_bins=2,
  )
  assert_true(!cuts.is_empty())
  let (ml, mr) = @gbdt.enforce_monotone_pair(5.0, 1.0, 1)
  assert_true(ml <= mr && ml_approx(ml, 3.0))
  let xm = @spec.from_flat_2d(4, 1, [0.0, 1.0, 2.0, 3.0])
  let stump = @gbdt.MonotoneStump::fit(
    xm,
    [-1.0, -2.0, -3.0, -4.0],
    [1.0, 1.0, 1.0, 1.0],
    feature=0,
    mono=1,
  )
  let mp = stump.predict(xm)
  assert_true(mp[0] <= mp[3])
  assert_eq(@gbdt.dart_drop_indices(10, drop_rate=0.5).length(), 10)
  let ot = @gbdt.ObliviousTree::fit(xm, [1.0, 1.5, 4.0, 4.5], depth=2)
  assert_true(ot.predict_row([3.0]) > ot.predict_row([0.0]))
  assert_eq(ot.predict(xm).length(), 4)

  // Linear factorization & calibration
  let xf = @spec.from_flat_2d(4, 2, [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])
  let fm = @linear.Fm::fit(xf, [0.0, 1.0, 1.0, 3.0], k=2, epochs=40)
  assert_eq(fm.predict(xf).length(), 4)
  let bpr = @linear.Bpr::fit(3, 4, [(0, 1), (1, 2), (2, 3)], epochs=30)
  let _ = bpr.score(0, 1)
  let als = @linear.Als::fit(
    @spec.from_flat_2d(2, 2, [1.0, 0.0, 0.0, 1.0]),
    rank=2,
    iters=10,
  )
  let _ = als.score(0, 0)
  let cal = @linear.Calibrator::fit_platt([-2.0, -1.0, 1.0, 2.0], [0, 0, 1, 1])
  let cprobs = cal.predict_proba([-2.0, 2.0])
  assert_true(cprobs[1] > cprobs[0])
  let ys = @spec.from_flat_2d(4, 2, [0.0, 1.0, 1.0, 2.0, 1.0, 0.0, 2.0, 1.0])
  let mor = @linear.MultiOutReg::fit(xf, ys)
  assert_eq(mor.predict(xf).shape(), [4, 2])
  let ch = @linear.RegressorChain::fit(xf, ys)
  assert_eq(ch.predict(xf).shape(), [4, 2])

  // Spec: KernelShap efficiency axiom, PDP/ICE, forecasting
  let (bv, phi) = @spec.kernel_shap([2.0, 3.0], [0.0, 0.0], r => {
    2.0 * r[0] + 5.0 * r[1]
  })
  assert_true(ml_approx(bv + phi[0] + phi[1], 19.0, tol=1.0e-6))
  assert_true(ml_approx(phi[0], 4.0, tol=1.0e-6))
  assert_true(ml_approx(phi[1], 15.0, tol=1.0e-6))
  let pdp = @spec.pdp_1d(xf, 0, [0.0, 1.0], m => {
    let (n, d, dt) = @spec.to_flat_2d(m)
    Array::makei(n, i => 3.0 * dt[i * d])
  })
  assert_true(ml_approx(pdp[0], 0.0) && ml_approx(pdp[1], 3.0))
  let ice = @spec.ice_curves(xf, 0, [0.0, 1.0], m => {
    let (n, d, dt) = @spec.to_flat_2d(m)
    Array::makei(n, i => 3.0 * dt[i * d])
  })
  assert_eq(ice.length(), 4)
  let (lx, ly) = @spec.lag_features([1.0, 2.0, 3.0, 4.0, 5.0], 2)
  assert_eq(lx.shape(), [3, 2])
  assert_true(ml_approx(ly[0], 3.0))
  let rec = @spec.forecast_recursive([1.0, 2.0], 2, 3, w => w[0] + w[1])
  assert_eq(rec, [3.0, 5.0, 8.0])

  // Preprocess: SMOTE / Tomek / ADASYN
  let xb = @spec.from_flat_2d(6, 1, [0.0, 0.1, 0.2, 0.3, 1.0, 1.1])
  let yb = [0, 0, 0, 0, 1, 1]
  let (sx, sy) = @preprocess.border_smote(
    xb,
    yb,
    minority_label=1,
    k=2,
    n_synthetic=2,
  )
  assert_eq(sy.length(), 8)
  assert_eq(sx.shape(), [8, 1])
  let aw = @preprocess.adasyn_weights(xb, yb, minority_label=1, k=2)
  assert_eq(aw.length(), 2)
  let _ = @preprocess.tomek_links(xb, yb)

  // Survival forest & Uplift tree
  let sf = @survival.SurvForest::fit(
    xm,
    [10.0, 8.0, 2.0, 1.0],
    [true, true, true, true],
    n_trees=4,
  )
  assert_eq(sf.predict_risk(xm).length(), 4)
  let ut = @causal.UpliftTree::fit(xm, [1, 0, 1, 0], [1.0, 1.0, 5.0, 1.0])
  let up = ut.predict(xm)
  assert_true(up[2] > up[0])
  let _ = @causal.auuc_score(up, [1, 0, 1, 0], [1.0, 1.0, 5.0, 1.0])

  // Conformal LAC/RAPS
  let q_lac = @conformal.lac_calibrate(
    [[0.9, 0.1], [0.8, 0.2], [0.7, 0.3]],
    [0, 0, 0],
    alpha=0.1,
  )
  assert_true(@conformal.lac_predict_sets([0.9, 0.1], q_lac).contains(0))
  assert_true(
    !@conformal.raps_predict_sets([0.8, 0.15, 0.05], 0.9, k_reg=1, lam_reg=0.1).is_empty(),
  )

  // Online Hoeffding stump
  let hs = @tree.HoeffdingStump::new(0, 1.0)
  hs.partial_fit([0.5], 2.0)
  hs.partial_fit([0.5], 4.0)
  hs.partial_fit([2.0], 10.0)
  assert_true(ml_approx(hs.predict_one([0.5]), 3.0))
  assert_true(ml_approx(hs.predict_one([2.0]), 10.0))
  assert_true(@tree.hoeffding_bound(1.0, 100) < @tree.hoeffding_bound(1.0, 10))
}
