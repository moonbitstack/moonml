///|
/// Estimate Kaplan-Meier survival curve by delegating directly to `@moonstat/glm.kaplan_meier`.
pub fn fit_kaplan_meier(
  times : ArrayView[Double],
  events : ArrayView[Bool],
) -> @glm.KaplanMeierFit raise @spec.Refused {
  @glm.kaplan_meier(times, events) catch {
    e => raise @spec.Refused::Param(e.message())
  }
}

///|
/// Estimate Nelson-Aalen cumulative hazard curve by delegating directly to `@moonstat/glm.nelson_aalen`.
pub fn fit_nelson_aalen(
  times : ArrayView[Double],
  events : ArrayView[Bool],
) -> @glm.NelsonAalenFit raise @spec.Refused {
  @glm.nelson_aalen(times, events) catch {
    e => raise @spec.Refused::Param(e.message())
  }
}

///|
/// Fit Cox proportional hazards model delegating Breslow partial likelihood directly to `@moonstat/glm.fit_cox_ph`.
pub fn fit_cox(
  x : @moonvec.NDArray,
  times : ArrayView[Double],
  events : ArrayView[Bool],
) -> @glm.CoxPhFit raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let rows = Array::makei(n, fn(i) {
    Array::makei(d, fn(j) { data[i * d + j] })
  })
  @glm.fit_cox_ph(rows, times, events) catch {
    e => raise @spec.Refused::Convergence(e.message())
  }
}

///|
/// Fit right-censored Weibull AFT model delegating directly to `@moonstat/glm.fit_weibull_aft`.
pub fn fit_weibull_aft(
  x : @moonvec.NDArray,
  times : ArrayView[Double],
  events : ArrayView[Bool],
) -> @glm.WeibullAftFit raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let rows = Array::makei(n, fn(i) {
    Array::makei(d, fn(j) { data[i * d + j] })
  })
  @glm.fit_weibull_aft(rows, times, events) catch {
    e => raise @spec.Refused::Convergence(e.message())
  }
}

///|
/// Evaluate Harrell's C-index delegating directly to `@moonstat/metrics.concordance_index`.
pub fn c_index(
  times : ArrayView[Double],
  events : ArrayView[Bool],
  risk_scores : ArrayView[Double],
) -> Double raise @spec.Refused {
  @metrics.concordance_index(times, events, risk_scores) catch {
    e => raise @spec.Refused::Param(e.message())
  }
}

///|
/// Compute two-sample log-rank survival test delegating directly to `@moonstat/hyp.log_rank_test`.
pub fn log_rank(
  t1 : ArrayView[Double],
  e1 : ArrayView[Bool],
  t2 : ArrayView[Double],
  e2 : ArrayView[Bool],
) -> Double raise @spec.Refused {
  let res = @hyp.log_rank_test(t1, e1, t2, e2) catch {
    e => raise @spec.Refused::Param(e.message())
  }
  res.stat
}
