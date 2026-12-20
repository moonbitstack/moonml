///|
/// Result of cross-fitted Double Machine Learning (`DoubleMLPLR`) ATE estimation.
#derive(Eq, Debug)
pub(all) struct DmlResult {
  ate : Double
  se : Double
  ci_low : Double
  ci_high : Double
}

///|
/// Chernozhukov cross-fitted Partially Linear Regression Double Machine Learning (`DoubleMLPLR`).
/// Eliminates high-dimensional confounding bias via orthogonalized residuals `y_res = y - g(X)`,
/// `t_res = t - m(X)` fit strictly out-of-fold.
pub fn double_ml_plr(
  x : @moonvec.NDArray,
  treatment : Array[Double],
  outcome : Array[Double],
  n_splits~ : Int32 = 3,
  alpha~ : Double = 1.0,
  seed~ : UInt64 = 42UL,
) -> DmlResult raise @spec.Refused {
  let (n, _, _) = @spec.to_flat_2d(x)
  if treatment.length() != n || outcome.length() != n {
    raise @spec.Refused::Shape("x, treatment, and outcome lengths must match")
  }
  let folds = @split.k_fold(n, n_splits~, shuffle=true, seed~) catch {
    e => raise @spec.Refused::Param(e.message())
  }
  let y_res = Array::make(n, 0.0)
  let t_res = Array::make(n, 0.0)
  for fold in folds {
    let x_tr = @spec.subset_rows(x, fold.train)
    let x_va = @spec.subset_rows(x, fold.val)
    let y_tr = Array::makei(fold.train.length(), fn(i) {
      outcome[fold.train[i]]
    })
    let t_tr = Array::makei(fold.train.length(), fn(i) {
      treatment[fold.train[i]]
    })
    let g_hat = @spec.Regressor::fit(@linear.Ridge::new(alpha~), x_tr, y_tr)
    let m_hat = @spec.Regressor::fit(@linear.Ridge::new(alpha~), x_tr, t_tr)
    let y_pred = @spec.Regressor::predict(g_hat, x_va)
    let t_pred = @spec.Regressor::predict(m_hat, x_va)
    for i = 0; i < fold.val.length(); i = i + 1 {
      let idx = fold.val[i]
      y_res[idx] = outcome[idx] - y_pred[i]
      t_res[idx] = treatment[idx] - t_pred[i]
    }
  }
  // Neyman-orthogonal estimator: theta = sum(t_res * y_res) / sum(t_res^2)
  let mut num = 0.0
  let mut den = 0.0
  for i = 0; i < n; i = i + 1 {
    num += t_res[i] * y_res[i]
    den += t_res[i] * t_res[i]
  }
  if den.abs() < 1.0e-12 {
    raise @spec.Refused::Param("treatment residuals collapsed to zero")
  }
  let theta = num / den
  let mut psi2 = 0.0
  for i = 0; i < n; i = i + 1 {
    let psi = (y_res[i] - theta * t_res[i]) * t_res[i]
    psi2 += psi * psi
  }
  let se = psi2.sqrt() / den
  { ate: theta, se, ci_low: theta - 1.96 * se, ci_high: theta + 1.96 * se, }
}

///|
/// T-Learner estimating Conditional Average Treatment Effects (CATE = mu_1(x) - mu_0(x))
/// using separate ridge outcome models on treated (`t == 1`) and control (`t == 0`) subsets.
pub fn t_learner_cate(
  x : @moonvec.NDArray,
  treatment : Array[Int32],
  outcome : Array[Double],
  x_eval : @moonvec.NDArray,
  alpha~ : Double = 0.5,
) -> Array[Double] raise @spec.Refused {
  let (n, _, _) = @spec.to_flat_2d(x)
  let idx0 : Array[Int32] = []
  let idx1 : Array[Int32] = []
  let y0 : Array[Double] = []
  let y1 : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    if treatment[i] == 1 {
      idx1.push(i)
      y1.push(outcome[i])
    } else {
      idx0.push(i)
      y0.push(outcome[i])
    }
  }
  if idx0.is_empty() || idx1.is_empty() {
    raise @spec.Refused::Param(
      "t_learner_cate requires both treated and control rows",
    )
  }
  let m0 = @spec.Regressor::fit(
    @linear.Ridge::new(alpha~),
    @spec.subset_rows(x, idx0),
    y0,
  )
  let m1 = @spec.Regressor::fit(
    @linear.Ridge::new(alpha~),
    @spec.subset_rows(x, idx1),
    y1,
  )
  let p0 = @spec.Regressor::predict(m0, x_eval)
  let p1 = @spec.Regressor::predict(m1, x_eval)
  Array::makei(p0.length(), fn(i) { p1[i] - p0[i] })
}

///|
/// Compute Qini coefficient measuring incremental uplift ranking quality over binary treatment.
pub fn qini_coefficient(
  outcome : ArrayView[Double],
  treatment : ArrayView[Int32],
  uplift_score : ArrayView[Double],
) -> Double raise @spec.Refused {
  let n = outcome.length()
  if n == 0 || treatment.length() != n || uplift_score.length() != n {
    raise @spec.Refused::Shape("uplift evaluation arrays must match")
  }
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(a, b) {
    if uplift_score[b] < uplift_score[a] {
      -1
    } else if uplift_score[b] > uplift_score[a] {
      1
    } else {
      0
    }
  })
  let mut tot_t = 0.0
  let mut tot_c = 0.0
  let mut sum_yt = 0.0
  let mut sum_yc = 0.0
  for i = 0; i < n; i = i + 1 {
    if treatment[i] == 1 {
      tot_t += 1.0
      sum_yt += outcome[i]
    } else {
      tot_c += 1.0
      sum_yc += outcome[i]
    }
  }
  if tot_t == 0.0 || tot_c == 0.0 {
    return 0.0
  }
  let mut nt = 0.0
  let mut nc = 0.0
  let mut yt = 0.0
  let mut yc = 0.0
  let mut area = 0.0
  let total_gain = sum_yt - sum_yc * (tot_t / tot_c)
  for i = 0; i < n; i = i + 1 {
    let idx = order[i]
    if treatment[idx] == 1 {
      nt += 1.0
      yt += outcome[idx]
    } else {
      nc += 1.0
      yc += outcome[idx]
    }
    let gain = yt - (if nc > 0.0 { yc * (nt / nc) } else { 0.0 })
    let rand_gain = total_gain * ((i + 1).to_double() / n.to_double())
    area += gain - rand_gain
  }
  area / n.to_double()
}
