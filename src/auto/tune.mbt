///|
/// Result of `@moonopt/bo` hyperparameter tuning for Ridge regression.
pub(all) struct TuneResult {
  best_alpha : Double
  best_cv_mse : Double
  model : @linear.Ridge
}

///|
/// Cost-frugal hyperparameter tuner wrapping `@moonopt/bo.CfoOptimizer`.
pub struct CfoTuner {
  space : @optspec.SearchSpace
  initial_step : Double
  seed : UInt64
}

///|
/// Creates a `CfoTuner` over a `@moonopt/spec.SearchSpace`.
pub fn CfoTuner::new(
  space : @optspec.SearchSpace,
  initial_step~ : Double = 0.25,
  seed~ : UInt64 = 42UL,
) -> CfoTuner {
  { space, initial_step, seed, }
}

///|
/// Run ask-tell optimization for `max_trials` evaluations and return all trials.
pub fn CfoTuner::run(
  self : CfoTuner,
  max_trials : Int32,
  eval_fn : (Map[String, Double]) -> Double,
) -> Array[@optspec.Trial] {
  let opt = @bo.CfoOptimizer::new(
    self.space,
    initial_step=self.initial_step,
    seed=self.seed,
  )
  let trials : Array[@optspec.Trial] = []
  for id = 0; id < max_trials; id = id + 1 {
    let params = @optspec.AskTellOptimizer::ask(opt)
    let loss = eval_fn(params)
    let tr = @optspec.Trial::complete(id, params, [loss])
    @optspec.AskTellOptimizer::tell(opt, tr)
    trials.push(tr)
  }
  trials
}

///|
/// Tune Ridge `alpha` in `[alpha_min, alpha_max]` (log10 space) via `@moonopt/bo.CfoOptimizer`.
pub fn tune_ridge_cfo(
  x : @moonvec.NDArray,
  y : Array[Double],
  alpha_min~ : Double = 1.0e-4,
  alpha_max~ : Double = 100.0,
  folds~ : Int32 = 3,
  max_trials~ : Int32 = 16,
  seed~ : UInt64 = 42UL,
) -> TuneResult raise @spec.Refused {
  if alpha_min <= 0.0 || alpha_min >= alpha_max {
    raise @spec.Refused::Param(
      "tune_ridge_cfo: require 0 < alpha_min < alpha_max",
    )
  }
  let (n, _) = @spec.shape2d(x)
  if y.length() != n.to_int() {
    raise @spec.Refused::Shape("tune_ridge_cfo: X and y row count mismatch")
  }
  let splits = @spec.kfold_split(n, folds, seed=seed.to_int())
  let fold_data : Array[
    (@moonvec.NDArray, Array[Double], @moonvec.NDArray, Array[Double]),
  ] = []
  for pair in splits {
    let (tr_idx, va_idx) = pair
    fold_data.push(
      (
        @spec.subset_rows(x, tr_idx),
        tr_idx.map(fn(i) { y[i] }),
        @spec.subset_rows(x, va_idx),
        va_idx.map(fn(i) { y[i] }),
      ),
    )
  }
  let space = @optspec.SearchSpace::new().add_float(
    "log_alpha",
    @math.log10(alpha_min),
    @math.log10(alpha_max),
  ) catch {
    e => raise @spec.Refused::Param(e.message())
  }
  let trials = CfoTuner::new(space, seed~).run(max_trials, fn(p) {
    let log_alpha = p.get("log_alpha").unwrap_or(0.0)
    let alpha = @math.pow(10.0, log_alpha)
    let mut sum_mse = 0.0
    for f in fold_data {
      let (x_tr, y_tr, x_va, y_va) = f
      let score : Result[Double, @spec.Refused] = Ok(
        {
          let fitted = @linear.Ridge::new(alpha~).fit(x_tr, y_tr)
          let pv = fitted.predict(x_va)
          @spec.mse(y_va, pv)
        },
      ) catch {
        e => Err(e)
      }
      match score {
        Ok(v) => sum_mse = sum_mse + v
        Err(_) => return 1.0e12
      }
    }
    sum_mse / fold_data.length().to_double()
  })
  let mut best_log = 0.0
  let mut best_mse = 1.0e300
  for tr in trials {
    let v = tr.primary_value()
    if v < best_mse {
      best_mse = v
      best_log = tr.params.get("log_alpha").unwrap_or(0.0)
    }
  }
  let best_alpha = @math.pow(10.0, best_log).max(alpha_min).min(alpha_max)
  let model = @linear.Ridge::new(alpha=best_alpha).fit(x, y)
  { best_alpha, best_cv_mse: best_mse, model, }
}

///|
/// Multi-objective TPE tuner wrapping `@moonopt/bo.MotpeOptimizer` for accuracy-latency trade-offs.
pub struct MotpeTuner {
  space : @optspec.SearchSpace
  gamma : Double
  seed : UInt64
}

///|
/// Creates a `MotpeTuner` over a `@moonopt/spec.SearchSpace`.
pub fn MotpeTuner::new(
  space : @optspec.SearchSpace,
  gamma~ : Double = 0.25,
  seed~ : UInt64 = 42UL,
) -> MotpeTuner {
  { space, gamma, seed, }
}

///|
/// Run multi-objective ask-tell optimization returning recorded trials.
pub fn MotpeTuner::run(
  self : MotpeTuner,
  max_trials : Int32,
  eval_fn : (Map[String, Double]) -> Double,
) -> Array[@optspec.Trial] {
  let opt = @bo.MotpeOptimizer::new(
    self.space,
    gamma=self.gamma,
    seed=self.seed,
  )
  let trials : Array[@optspec.Trial] = []
  for id = 0; id < max_trials; id = id + 1 {
    let params = @optspec.AskTellOptimizer::ask(opt)
    let score = eval_fn(params)
    let tr = @optspec.Trial::complete(id, params, [score])
    @optspec.AskTellOptimizer::tell(opt, tr)
    trials.push(tr)
  }
  trials
}

///|
/// Constrained Expected Improvement tuner wrapping `@moonopt/bo.ConstrainedEiOptimizer`.
pub struct ConstrainedEi {
  space : @optspec.SearchSpace
  feas_weight : Double
  seed : UInt64
}

///|
/// Creates a `ConstrainedEi` optimizer penalizing infeasible candidates.
pub fn ConstrainedEi::new(
  space : @optspec.SearchSpace,
  feas_weight~ : Double = 1.0,
  seed~ : UInt64 = 42UL,
) -> ConstrainedEi {
  { space, feas_weight, seed, }
}

///|
/// Run constrained ask-tell optimization returning all recorded trials.
pub fn ConstrainedEi::run(
  self : ConstrainedEi,
  max_trials : Int32,
  eval_fn : (Map[String, Double]) -> Double,
) -> Array[@optspec.Trial] {
  let opt = @bo.ConstrainedEiOptimizer::new(
    self.space,
    feas_weight=self.feas_weight,
    seed=self.seed,
  )
  let trials : Array[@optspec.Trial] = []
  for id = 0; id < max_trials; id = id + 1 {
    let params = @optspec.AskTellOptimizer::ask(opt)
    let score = eval_fn(params)
    let tr = @optspec.Trial::complete(id, params, [score])
    @optspec.AskTellOptimizer::tell(opt, tr)
    trials.push(tr)
  }
  trials
}

///|
/// Create an ASHA early-stopping scheduler backed by `@moonopt/bo.AshaScheduler`.
pub fn asha_scheduler(
  min_resource~ : Double = 1.0,
  max_resource~ : Double = 16.0,
  reduction_factor~ : Double = 2.0,
) -> @bo.AshaScheduler {
  @bo.AshaScheduler::new(min_resource~, max_resource~, reduction_factor~)
}

///|
/// Functional ANOVA hyperparameter importance backed by `@moonopt/bo.fanova_importance`.
pub fn fanova(
  trials : Array[@optspec.Trial],
  param_names : Array[String],
  n_bins~ : Int32 = 4,
) -> Map[String, Double] {
  @bo.fanova_importance(trials, param_names, n_bins~)
}
