///|
/// Cross-validation result of one candidate classifier in an AutoClassifier run.
pub(all) struct ClfTrialResult {
  name : String
  cv_accuracy : Double
}

///|
/// Automated binary/multiclass model selection over a `@moondask.Graph` DAG using
/// stratified K-fold cross-validation.
pub struct AutoClassifier {
  folds : Int32
  seed : Int32
  best_name : String
  best_cv_accuracy : Double
  trials : Array[ClfTrialResult]
  nb_model : @linear.GaussianNB?
  logreg_model : @linear.LogisticRegression?
  svc_model : @linear.SVC?
  rf_model : @tree.RandomForestClassifier?
  gbdt_model : @gbdt.GBDTClassifier?
}

///|
/// Creates an AutoClassifier with `folds` folds (default `3`) and shuffle `seed` (default `42`).
pub fn AutoClassifier::new(
  folds~ : Int32 = 3,
  seed~ : Int32 = 42,
) -> AutoClassifier raise @spec.Refused {
  if folds < 2 {
    raise @spec.Refused::Param("AutoClassifier: folds must be >= 2")
  }
  {
    folds,
    seed,
    best_name: "",
    best_cv_accuracy: 0.0,
    trials: [],
    nb_model: None,
    logreg_model: None,
    svc_model: None,
    rf_model: None,
    gbdt_model: None,
  }
}

///|
fn eval_cv_acc(
  x : @moonvec.NDArray,
  y : Array[Int32],
  splits : Array[(Array[Int32], Array[Int32])],
  fit_pred : (@moonvec.NDArray, Array[Int32], @moonvec.NDArray) -> Array[Int32] raise @spec.Refused,
) -> Double raise @spec.Refused {
  let mut tot = 0.0
  for sp in splits {
    let x_tr = @spec.subset_rows(x, sp.0)
    let y_tr = sp.0.map(i => y[i])
    let x_va = @spec.subset_rows(x, sp.1)
    let y_va = sp.1.map(i => y[i])
    tot += @spec.accuracy_score(y_va, fit_pred(x_tr, y_tr, x_va))
  }
  tot / splits.length().to_double()
}

///|
pub fn AutoClassifier::fit(
  self : AutoClassifier,
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> AutoClassifier raise @spec.Refused {
  let splits = @spec.stratified_kfold_split(y, self.folds, seed=self.seed)
  let seed = self.seed
  let reg = @moondask.Registry::new()
  reg.add("cv_nb", _ => {
    @json.Json::number(
      eval_cv_acc(x, y, splits, (xt, yt, xv) => {
        @linear.GaussianNB::new().fit(xt, yt).predict(xv)
      }),
    )
  })
  reg.add("cv_logreg", _ => {
    @json.Json::number(
      eval_cv_acc(x, y, splits, (xt, yt, xv) => {
        @linear.LogisticRegression::new(c=1.0).fit(xt, yt).predict(xv)
      }),
    )
  })
  reg.add("cv_svc", _ => {
    @json.Json::number(
      eval_cv_acc(x, y, splits, (xt, yt, xv) => {
        @linear.SVC::new(c=2.0, kernel=@linear.Kernel::Rbf(0.5))
        .fit(xt, yt)
        .predict(xv)
      }),
    )
  })
  reg.add("cv_rf", _ => {
    @json.Json::number(
      eval_cv_acc(x, y, splits, (xt, yt, xv) => {
        @tree.RandomForestClassifier::new(n_estimators=10, seed~)
        .fit(xt, yt)
        .predict(xv)
      }),
    )
  })
  reg.add("cv_gbdt", _ => {
    @json.Json::number(
      eval_cv_acc(x, y, splits, (xt, yt, xv) => {
        @gbdt.GBDTClassifier::new(n_estimators=15).fit(xt, yt).predict(xv)
      }),
    )
  })
  let g = @moondask.Graph::new()
  let cands = [
    ("gaussian_nb", "cv_nb"),
    ("logistic", "cv_logreg"),
    ("svc_rbf", "cv_svc"),
    ("rf_10", "cv_rf"),
    ("gbdt_15", "cv_gbdt"),
  ]
  for pair in cands {
    g.call(pair.0, [], name=pair.1) catch {
      _ => raise @spec.Refused::Shape("moondask graph build failed")
    }
  }
  g.validate() catch {
    _ => raise @spec.Refused::Shape("moondask graph validation failed")
  }
  let order = g.topological() catch {
    _ => raise @spec.Refused::Shape("moondask topological sort failed")
  }
  let trials : Array[ClfTrialResult] = []
  for key in order {
    let task = match g.get(key) {
      Some(t) => t
      None => raise @spec.Refused::Shape("missing task")
    }
    let out = match task.body {
      @moondask.Body::Call(name~, args~) =>
        reg.run(name, @moondask.Inputs::new(args~, deps=Map([]))) catch {
          _ => raise @spec.Refused::Convergence("automl clf trial failed")
        }
      _ => raise @spec.Refused::Shape("unexpected body")
    }
    match out {
      Number(acc, ..) => trials.push({ name: key, cv_accuracy: acc, })
      _ => ()
    }
  }
  let mut best = trials[0]
  for tr in trials {
    if tr.cv_accuracy > best.cv_accuracy {
      best = tr
    }
  }
  let mut nb_model : @linear.GaussianNB? = None
  let mut logreg_model : @linear.LogisticRegression? = None
  let mut svc_model : @linear.SVC? = None
  let mut rf_model : @tree.RandomForestClassifier? = None
  let mut gbdt_model : @gbdt.GBDTClassifier? = None
  match best.name {
    "gaussian_nb" => nb_model = Some(@linear.GaussianNB::new().fit(x, y))
    "logistic" =>
      logreg_model = Some(@linear.LogisticRegression::new(c=1.0).fit(x, y))
    "svc_rbf" =>
      svc_model = Some(
        @linear.SVC::new(c=2.0, kernel=@linear.Kernel::Rbf(0.5)).fit(x, y),
      )
    "rf_10" =>
      rf_model = Some(
        @tree.RandomForestClassifier::new(n_estimators=10, seed=self.seed).fit(
          x, y,
        ),
      )
    _ => gbdt_model = Some(@gbdt.GBDTClassifier::new(n_estimators=15).fit(x, y))
  }
  {
    folds: self.folds,
    seed: self.seed,
    best_name: best.name,
    best_cv_accuracy: best.cv_accuracy,
    trials,
    nb_model,
    logreg_model,
    svc_model,
    rf_model,
    gbdt_model,
  }
}

///|
pub fn AutoClassifier::predict(
  self : AutoClassifier,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  match self.nb_model {
    Some(m) => return m.predict(x)
    None => ()
  }
  match self.logreg_model {
    Some(m) => return m.predict(x)
    None => ()
  }
  match self.svc_model {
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
  raise @spec.Refused::NotFitted("AutoClassifier is not fitted")
}

///|
pub fn AutoClassifier::predict_proba(
  self : AutoClassifier,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  match self.nb_model {
    Some(m) => return m.predict_proba(x)
    None => ()
  }
  match self.logreg_model {
    Some(m) => return m.predict_proba(x)
    None => ()
  }
  match self.svc_model {
    Some(m) => return m.predict_proba(x)
    None => ()
  }
  match self.rf_model {
    Some(m) => return m.predict_proba(x)
    None => ()
  }
  match self.gbdt_model {
    Some(m) => return m.predict_proba(x)
    None => ()
  }
  raise @spec.Refused::NotFitted("AutoClassifier is not fitted")
}
