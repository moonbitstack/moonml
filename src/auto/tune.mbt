///|
/// Result of `moonopt/bo` PSO hyperparameter tuning for Ridge regression.
pub(all) struct TuneResult {
  best_alpha : Double
  best_cv_mse : Double
  model : @linear.Ridge
}

///|
/// Tune Ridge `alpha` in `[alpha_min, alpha_max]` (log10 space) using
/// `moonopt/bo::solve_pso` over k-fold cross-validation MSE.
pub fn tune_ridge_pso(
  x : @moonvec.NDArray,
  y : Array[Double],
  alpha_min~ : Double = 1.0e-4,
  alpha_max~ : Double = 100.0,
  folds~ : Int32 = 3,
  n_particles~ : Int32 = 8,
  max_iter~ : Int32 = 12,
  seed~ : UInt64 = 42UL,
) -> TuneResult raise @spec.Refused {
  if alpha_min <= 0.0 || alpha_min >= alpha_max {
    raise @spec.Refused::Param(
      "tune_ridge_pso: require 0 < alpha_min < alpha_max",
    )
  }
  let (n, _) = @spec.shape2d(x)
  if y.length() != n.to_int() {
    raise @spec.Refused::Shape("tune_ridge_pso: X and y row count mismatch")
  }
  let splits = @spec.kfold_split(n, folds, seed=seed.to_int())
  let fold_data : Array[
    (@moonvec.NDArray, Array[Double], @moonvec.NDArray, Array[Double]),
  ] = []
  for pair in splits {
    let (tr_idx, va_idx) = pair
    let x_tr = @spec.subset_rows(x, tr_idx)
    let x_va = @spec.subset_rows(x, va_idx)
    let y_tr : Array[Double] = []
    for idx in tr_idx {
      y_tr.push(y[idx.to_int()])
    }
    let y_va : Array[Double] = []
    for idx in va_idx {
      y_va.push(y[idx.to_int()])
    }
    fold_data.push((x_tr, y_tr, x_va, y_va))
  }
  let log_min = @math.log10(alpha_min)
  let log_max = @math.log10(alpha_max)
  let cv_obj = fn(params : Array[Double]) -> Double {
    let alpha = @math.pow(10.0, params[0])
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
  }
  let res = @swarm.solve_pso(
    cv_obj,
    [log_min],
    [log_max],
    n_particles~,
    max_iter~,
    seed~,
  )
  let raw_alpha = @math.pow(10.0, res.x[0])
  let best_alpha = if raw_alpha < alpha_min {
    alpha_min
  } else if raw_alpha > alpha_max {
    alpha_max
  } else {
    raw_alpha
  }
  let model = @linear.Ridge::new(alpha=best_alpha).fit(x, y)
  { best_alpha, best_cv_mse: res.objective, model, }
}
