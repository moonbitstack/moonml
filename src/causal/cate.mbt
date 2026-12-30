///|
/// S-Learner estimating CATE by fitting a single outcome model with treatment appended as a feature.
pub fn s_learner_cate(
  x : @moonvec.NDArray,
  treatment : Array[Int32],
  outcome : Array[Double],
  x_eval : @moonvec.NDArray,
  alpha~ : Double = 0.5,
) -> Array[Double] raise @spec.Refused {
  let (n, d, xdata) = @spec.to_flat_2d(x)
  let (m, de, edata) = @spec.to_flat_2d(x_eval)
  if de != d || treatment.length() != n || outcome.length() != n {
    raise @spec.Refused::Shape("s_learner_cate: dimension mismatch")
  }
  let aug = Array::make(n * (d + 1), 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      aug[i * (d + 1) + j] = xdata[i * d + j]
    }
    aug[i * (d + 1) + d] = treatment[i].to_double()
  }
  let model = @spec.Regressor::fit(
    @linear.Ridge::new(alpha~),
    @spec.from_flat_2d(n, d + 1, aug),
    outcome,
  )
  let e1 = Array::make(m * (d + 1), 0.0)
  let e0 = Array::make(m * (d + 1), 0.0)
  for i = 0; i < m; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      e1[i * (d + 1) + j] = edata[i * d + j]
      e0[i * (d + 1) + j] = edata[i * d + j]
    }
    e1[i * (d + 1) + d] = 1.0
    e0[i * (d + 1) + d] = 0.0
  }
  let p1 = @spec.Regressor::predict(model, @spec.from_flat_2d(m, d + 1, e1))
  let p0 = @spec.Regressor::predict(model, @spec.from_flat_2d(m, d + 1, e0))
  Array::makei(m, fn(i) { p1[i] - p0[i] })
}

///|
/// X-Learner (Künzel et al.) for CATE under severe treatment/control imbalance.
pub fn x_learner_cate(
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
      "x_learner_cate requires both treated and control rows",
    )
  }
  let x0 = @spec.subset_rows(x, idx0)
  let x1 = @spec.subset_rows(x, idx1)
  let mu0 = @spec.Regressor::fit(@linear.Ridge::new(alpha~), x0, y0)
  let mu1 = @spec.Regressor::fit(@linear.Ridge::new(alpha~), x1, y1)
  let mu0_on_1 = @spec.Regressor::predict(mu0, x1)
  let mu1_on_0 = @spec.Regressor::predict(mu1, x0)
  let d1 = Array::makei(idx1.length(), fn(i) { y1[i] - mu0_on_1[i] })
  let d0 = Array::makei(idx0.length(), fn(i) { mu1_on_0[i] - y0[i] })
  let tau1 = @spec.Regressor::fit(@linear.Ridge::new(alpha~), x1, d1)
  let tau0 = @spec.Regressor::fit(@linear.Ridge::new(alpha~), x0, d0)
  let p_treat = idx1.length().to_double() / n.to_double()
  let t1 = @spec.Regressor::predict(tau1, x_eval)
  let t0 = @spec.Regressor::predict(tau0, x_eval)
  Array::makei(t1.length(), fn(i) { p_treat * t0[i] + (1.0 - p_treat) * t1[i] })
}

///|
/// Doubly-Robust Learner (`DR-Learner`) combining outcome regressions and propensity scores
/// for consistent CATE estimation when either nuisance model is well-specified.
pub fn dr_learner_cate(
  x : @moonvec.NDArray,
  treatment : Array[Int32],
  outcome : Array[Double],
  x_eval : @moonvec.NDArray,
  alpha~ : Double = 0.5,
  clip_e~ : Double = 0.05,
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
      "dr_learner_cate requires both treated and control rows",
    )
  }
  let mu0 = @spec.Regressor::fit(
    @linear.Ridge::new(alpha~),
    @spec.subset_rows(x, idx0),
    y0,
  )
  let mu1 = @spec.Regressor::fit(
    @linear.Ridge::new(alpha~),
    @spec.subset_rows(x, idx1),
    y1,
  )
  let p0 = @spec.Regressor::predict(mu0, x)
  let p1 = @spec.Regressor::predict(mu1, x)
  let t_dbl = treatment.map(fn(t) { t.to_double() })
  let prop = @spec.Regressor::fit(@linear.Ridge::new(alpha~), x, t_dbl)
  let e_raw = @spec.Regressor::predict(prop, x)
  let pseudo = Array::makei(n, fn(i) {
    let e = e_raw[i].max(clip_e).min(1.0 - clip_e)
    let ti = t_dbl[i]
    let yi = outcome[i]
    p1[i] -
    p0[i] +
    ti * (yi - p1[i]) / e -
    (1.0 - ti) * (yi - p0[i]) / (1.0 - e)
  })
  let tau = @spec.Regressor::fit(@linear.Ridge::new(alpha~), x, pseudo)
  @spec.Regressor::predict(tau, x_eval)
}
