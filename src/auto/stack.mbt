///|
/// Cross-validation result of one candidate model in an AutoRegressor run.
pub(all) struct TrialResult {
  name : String
  cv_mse : Double
}

///|
/// Tabular AutoML regressor that evaluates several candidate regressors with k-fold CV and keeps the best.
pub struct AutoRegressor {
  folds : Int32
  seed : Int32
  best_name : String
  best_cv_mse : Double
  trials : Array[TrialResult]
  ridge_model : @linear.Ridge?
  lasso_model : @linear.Lasso?
  rf_model : @tree.RandomForestRegressor?
  gbdt_model : @gbdt.GBDT?
}

///|
/// Creates an AutoRegressor with `folds` folds (default `3`) and shuffle `seed` (default `42`).
pub fn AutoRegressor::new(
  folds~ : Int32 = 3,
  seed~ : Int32 = 42,
) -> AutoRegressor raise @spec.Refused {
  if folds < 2 {
    raise @spec.Refused::Param("folds must be >= 2")
  }
  AutoRegressor::{
    folds,
    seed,
    best_name: "",
    best_cv_mse: 0.0,
    trials: [],
    ridge_model: None,
    lasso_model: None,
    rf_model: None,
    gbdt_model: None,
  }
}

///|
fn eval_cv(
  x : @moonvec.NDArray,
  y : Array[Double],
  splits : Array[(Array[Int32], Array[Int32])],
  fit_pred : (@moonvec.NDArray, Array[Double], @moonvec.NDArray) -> Array[
    Double,
  ] raise @spec.Refused,
) -> Double raise @spec.Refused {
  let mut total = 0.0
  for sp in splits {
    let x_tr = @spec.subset_rows(x, sp.0)
    let y_tr = sp.0.map(fn(i) { y[i] })
    let x_va = @spec.subset_rows(x, sp.1)
    let y_va = sp.1.map(fn(i) { y[i] })
    let pred = fit_pred(x_tr, y_tr, x_va)
    total += @spec.mse(y_va, pred)
  }
  total / splits.length().to_double()
}

///|
pub fn AutoRegressor::fit(
  self : AutoRegressor,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> AutoRegressor raise @spec.Refused {
  let (n_rows, _) = @spec.shape2d(x)
  let splits = @spec.kfold_split(n_rows, self.folds, seed=self.seed)
  let reg = @moondask.Registry::new()
  let seed = self.seed
  reg.add("cv_ridge_0.1", _ => {
    let m = eval_cv(x, y, splits, (xt, yt, xv) => {
      @linear.Ridge::new(alpha=0.1).fit(xt, yt).predict(xv)
    })
    @json.Json::number(m)
  })
  reg.add("cv_ridge_1.0", _ => {
    let m = eval_cv(x, y, splits, (xt, yt, xv) => {
      @linear.Ridge::new(alpha=1.0).fit(xt, yt).predict(xv)
    })
    @json.Json::number(m)
  })
  reg.add("cv_lasso_0.1", _ => {
    let m = eval_cv(x, y, splits, (xt, yt, xv) => {
      @linear.Lasso::new(alpha=0.1).fit(xt, yt).predict(xv)
    })
    @json.Json::number(m)
  })
  reg.add("cv_rf_10", _ => {
    let m = eval_cv(x, y, splits, (xt, yt, xv) => {
      @tree.RandomForestRegressor::new(n_estimators=10, seed~)
      .fit(xt, yt)
      .predict(xv)
    })
    @json.Json::number(m)
  })
  reg.add("cv_gbdt_20", _ => {
    let m = eval_cv(x, y, splits, (xt, yt, xv) => {
      @gbdt.GBDT::new(n_estimators=20).fit(xt, yt).predict(xv)
    })
    @json.Json::number(m)
  })
  reg.add("select_best", inputs => {
    let mut best_key = ""
    let mut best_val = 1.0e300
    for k, v in inputs.deps {
      match v {
        Number(mse, ..) =>
          if mse < best_val {
            best_val = mse
            best_key = k
          }
        _ => ()
      }
    }
    @json.Json::string(best_key)
  })
  let g = @moondask.Graph::new()
  let candidates = [
    ("ridge_0.1", "cv_ridge_0.1"),
    ("ridge_1.0", "cv_ridge_1.0"),
    ("lasso_0.1", "cv_lasso_0.1"),
    ("rf_10", "cv_rf_10"),
    ("gbdt_20", "cv_gbdt_20"),
  ]
  let names : Array[String] = []
  for pair in candidates {
    names.push(pair.0)
    g.call(pair.0, [], name=pair.1) catch {
      _ => raise @spec.Refused::Shape("moondask graph build failed")
    }
  }
  g.call("select_best", names, name="select_best") catch {
    _ => raise @spec.Refused::Shape("moondask graph build failed")
  }
  g.validate() catch {
    _ => raise @spec.Refused::Shape("moondask graph validation failed")
  }
  let order = g.topological() catch {
    _ => raise @spec.Refused::Shape("moondask topological sort failed")
  }
  let results : Map[String, @json.Json] = Map([])
  let trials : Array[TrialResult] = []
  for key in order {
    let task = match g.get(key) {
      Some(t) => t
      None => raise @spec.Refused::Shape("missing task in graph")
    }
    let deps = @moondask.deps_of(task, results)
    let out = match task.body {
      @moondask.Body::Call(name~, args~) =>
        reg.run(name, @moondask.Inputs::new(args~, deps~)) catch {
          _ => raise @spec.Refused::Convergence("automl trial failed")
        }
      _ => raise @spec.Refused::Shape("unexpected body in automl graph")
    }
    results[key] = out
    if key != "select_best" {
      match out {
        Number(cv_mse, ..) => trials.push(TrialResult::{ name: key, cv_mse, })
        _ => ()
      }
    }
  }
  let mut best = trials[0]
  for tr in trials {
    if tr.cv_mse < best.cv_mse {
      best = tr
    }
  }
  let mut ridge_model : @linear.Ridge? = None
  let mut lasso_model : @linear.Lasso? = None
  let mut rf_model : @tree.RandomForestRegressor? = None
  let mut gbdt_model : @gbdt.GBDT? = None
  match best.name {
    "ridge_0.1" => ridge_model = Some(@linear.Ridge::new(alpha=0.1).fit(x, y))
    "ridge_1.0" => ridge_model = Some(@linear.Ridge::new(alpha=1.0).fit(x, y))
    "lasso_0.1" => lasso_model = Some(@linear.Lasso::new(alpha=0.1).fit(x, y))
    "rf_10" =>
      rf_model = Some(
        @tree.RandomForestRegressor::new(n_estimators=10, seed=self.seed).fit(
          x, y,
        ),
      )
    _ => gbdt_model = Some(@gbdt.GBDT::new(n_estimators=20).fit(x, y))
  }
  AutoRegressor::{
    folds: self.folds,
    seed: self.seed,
    best_name: best.name,
    best_cv_mse: best.cv_mse,
    trials,
    ridge_model,
    lasso_model,
    rf_model,
    gbdt_model,
  }
}

///|
pub fn AutoRegressor::predict(
  self : AutoRegressor,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  match self.ridge_model {
    Some(m) => return m.predict(x)
    None => ()
  }
  match self.lasso_model {
    Some(m) => return m.predict(x)
    None => ()
  }
  match self.rf_model {
    Some(m) => return m.predict(x)
    None => ()
  }
  match self.gbdt_model {
    Some(m) => return m.predict(x)
    None => ()
  }
  raise @spec.Refused::NotFitted("AutoRegressor is not fitted")
}
