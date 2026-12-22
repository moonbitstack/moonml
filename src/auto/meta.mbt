///|
/// Dataset meta-features summarizing scale, sparsity, and target spread for `MetaPortfolio` warm-start.
#derive(Eq, Debug)
pub(all) struct MetaFeatures {
  n_rows : Int32
  n_cols : Int32
  log_ratio : Double
  target_mean : Double
  target_std : Double
}

///|
/// Extract lightweight statistical meta-features from `(x, y)`.
pub fn extract_meta_features(
  x : @moonvec.NDArray,
  y : ArrayView[Double],
) -> MetaFeatures raise @spec.Refused {
  let (n, d, _) = @spec.to_flat_2d(x)
  let mut s = 0.0
  for v in y {
    s += v
  }
  let m = if y.is_empty() { 0.0 } else { s / y.length().to_double() }
  let mut ss = 0.0
  for v in y {
    let diff = v - m
    ss += diff * diff
  }
  let sd = if y.is_empty() { 0.0 } else { (ss / y.length().to_double()).sqrt() }
  {
    n_rows: n,
    n_cols: d,
    log_ratio: @math.ln(n.to_double() / d.to_double()),
    target_mean: m,
    target_std: sd,
  }
}

///|
/// Caruana greedy ensemble selection with replacement minimizing validation MSE.
/// Returns non-negative ensemble weights summing to `1.0`.
pub fn caruana_ensemble_weights(
  preds_list : Array[Array[Double]],
  y_val : Array[Double],
  n_steps~ : Int32 = 20,
) -> Array[Double] raise @spec.Refused {
  let m = preds_list.length()
  let n = y_val.length()
  if m == 0 || n == 0 {
    raise @spec.Refused::Shape(
      "caruana_ensemble_weights requires non-empty inputs",
    )
  }
  let counts = Array::make(m, 0.0)
  let cur_sum = Array::make(n, 0.0)
  for step = 1; step <= n_steps; step = step + 1 {
    let mut best_k = 0
    let mut best_mse = 1.0e300
    let sf = step.to_double()
    for k = 0; k < m; k = k + 1 {
      let pk = preds_list[k]
      let mut sse = 0.0
      for i = 0; i < n; i = i + 1 {
        let avg = (cur_sum[i] + pk[i]) / sf
        let e = avg - y_val[i]
        sse += e * e
      }
      let mse = sse / n.to_double()
      if mse < best_mse {
        best_mse = mse
        best_k = k
      }
    }
    counts[best_k] += 1.0
    for i = 0; i < n; i = i + 1 {
      cur_sum[i] += preds_list[best_k][i]
    }
  }
  let tot = n_steps.to_double()
  Array::makei(m, fn(k) { counts[k] / tot })
}

///|
/// Tune Ridge regularization using `@moonopt/bo.TpeOptimizer` (`AskTellOptimizer` + `fanova_importance`).
pub fn tune_ridge_tpe(
  x : @moonvec.NDArray,
  y : Array[Double],
  folds~ : Int32 = 3,
  n_trials~ : Int32 = 12,
  seed~ : UInt64 = 42UL,
) -> (Double, Double, Map[String, Double]) raise @spec.Refused {
  let space = @optspec.SearchSpace::new().add_float(
    "alpha",
    1.0e-3,
    100.0,
    log_scale=true,
  ) catch {
    e => raise @spec.Refused::Param(e.message())
  }
  let opt = @bo.TpeOptimizer::new(space, n_startup=4, n_candidates=16, seed~)
  let splits = @spec.kfold_split(y.length(), folds)
  let recorded : Array[@optspec.Trial] = []
  let mut best_alpha = 1.0
  let mut best_mse = 1.0e300
  for id = 0; id < n_trials; id = id + 1 {
    let params = @optspec.AskTellOptimizer::ask(opt)
    let alpha = params["alpha"]
    let mut sum_mse = 0.0
    for sp in splits {
      let (tr, va) = sp
      let x_tr = @spec.subset_rows(x, tr)
      let x_va = @spec.subset_rows(x, va)
      let y_tr = Array::makei(tr.length(), fn(i) { y[tr[i]] })
      let y_va = Array::makei(va.length(), fn(i) { y[va[i]] })
      let model = @spec.Regressor::fit(@linear.Ridge::new(alpha~), x_tr, y_tr)
      sum_mse += @spec.mse(y_va, @spec.Regressor::predict(model, x_va))
    }
    let avg_mse = sum_mse / folds.to_double()
    if avg_mse < best_mse {
      best_mse = avg_mse
      best_alpha = alpha
    }
    let tr = @optspec.Trial::complete(id, params, [avg_mse])
    recorded.push(tr)
    @optspec.AskTellOptimizer::tell(opt, tr)
  }
  let imp = @bo.fanova_importance(recorded, ["alpha"])
  (best_alpha, best_mse, imp)
}
