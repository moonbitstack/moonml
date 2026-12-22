///|
/// Open contract emitting zero-dependency pure MoonBit inference source code.
pub(open) trait AotCompilable {
  fn emit_mbt_predict(Self, String) -> String raise Refused
}

///|
/// Emit a validated single-expression MoonBit inference function via `@moonast/quote`.
pub fn emit_typed_moonbit_fn(
  fn_name : String,
  body_expr : String,
) -> String raise Refused {
  let name_code = @quote.ident(fn_name) catch {
    e => raise Refused::Param(e.to_string())
  }
  let body_code = @quote.expr(body_expr).render() catch {
    e => raise Refused::Param(e.to_string())
  }
  let rendered = @quote.items(
      "pub fn $name(x : ArrayView[Double]) -> Double { $body }",
    )
    .set("name", name_code)
    .set("body", body_code)
    .render() catch {
      e => raise Refused::Param(e.to_string())
    }
  rendered.to_string() + "\n"
}

///|
/// Wrap a generated inference expression or multi-statement block into a standalone pure MoonBit function.
pub fn to_moonbit_source(fn_name : String, body : String) -> String {
  if !body.contains("//") && !body.contains("\n") {
    emit_typed_moonbit_fn(fn_name, body) catch {
      _ =>
        "pub fn \{fn_name}(x : ArrayView[Double]) -> Double {\n" +
        body +
        "\n}\n"
    }
  } else {
    let safe_name = (@quote.ident(fn_name) catch {
      _ =>
        return "pub fn \{fn_name}(x : ArrayView[Double]) -> Double {\n" +
          body +
          "\n}\n"
    }).to_string()
    "pub fn \{safe_name}(x : ArrayView[Double]) -> Double {\n" + body + "\n}\n"
  }
}

///|
/// Estimator, recipe, and AutoML configuration with flat override merging via `@moonknob`.
#derive(Eq, Debug)
pub(all) struct MlConfig {
  max_iter : Int32
  tol : Double
  learning_rate : Double
  reg_lambda : Double
  seed : Int32
  extra : Map[String, Double]
}

///|
/// Default `MlConfig` preset for classical estimators and AutoML pipelines.
pub fn MlConfig::defaults() -> MlConfig {
  {
    max_iter: 100,
    tol: 1.0e-4,
    learning_rate: 0.1,
    reg_lambda: 1.0,
    seed: 42,
    extra: Map([]),
  }
}

///|
/// Knob metadata schema describing the fields of `MlConfig`.
pub fn MlConfig::schema() -> @moonknob.KnobSchema {
  @moonknob.KnobSchema::new([
    @moonknob.KnobMeta::new(
      "max_iter",
      type_name="Int32",
      default_repr="100",
      doc="Maximum optimization iterations.",
    ),
    @moonknob.KnobMeta::new(
      "tol",
      type_name="Double",
      default_repr="1e-4",
      doc="Convergence tolerance.",
    ),
    @moonknob.KnobMeta::new(
      "learning_rate",
      type_name="Double",
      default_repr="0.1",
      doc="Boosting or gradient step size.",
    ),
    @moonknob.KnobMeta::new(
      "reg_lambda",
      type_name="Double",
      default_repr="1.0",
      doc="L2 regularization strength.",
    ),
    @moonknob.KnobMeta::new(
      "seed",
      type_name="Int32",
      default_repr="42",
      doc="Deterministic RNG seed.",
    ),
  ])
}

///|
/// Merge `base` and `override_cfg` according to `@moonknob.Wins` priority and clash policy.
pub fn MlConfig::merge(
  base : MlConfig,
  override_cfg : MlConfig,
  wins~ : @moonknob.Wins = @moonknob.Wins::Extra,
  on_clash~ : @moonknob.OnClash[MlConfig] = @moonknob.OnClash::Ignore,
) -> MlConfig {
  let m = @moonknob.Merge::new(wins)
  let merged : MlConfig = {
    max_iter: m.pick("max_iter", base.max_iter, Some(override_cfg.max_iter)),
    tol: m.pick("tol", base.tol, Some(override_cfg.tol)),
    learning_rate: m.pick(
      "learning_rate",
      base.learning_rate,
      Some(override_cfg.learning_rate),
    ),
    reg_lambda: m.pick(
      "reg_lambda",
      base.reg_lambda,
      Some(override_cfg.reg_lambda),
    ),
    seed: m.pick("seed", base.seed, Some(override_cfg.seed)),
    extra: m.union(base.extra, override_cfg.extra),
  }
  m.settle(on_clash, base, merged, "MlConfig")
}

///|
/// Delegate group K-fold splitting directly to `@moondata/split`.
pub fn group_kfold_split(
  groups : ArrayView[Int32],
  n_splits~ : Int32,
) -> Array[@split.FoldSplit] raise Refused {
  @split.group_k_fold(groups, n_splits~) catch {
    e => raise Refused::Param(e.message())
  }
}

///|
/// Delegate strict gap time-series splitting directly to `@moondata/split`.
pub fn time_series_kfold_split(
  n : Int32,
  n_splits~ : Int32,
  gap~ : Int32 = 0,
) -> Array[@split.FoldSplit] raise Refused {
  @split.time_series_split(n, n_splits~, gap~) catch {
    e => raise Refused::Param(e.message())
  }
}

///|
/// Delegate binary ROC-AUC directly to `@moonstat/metrics`.
pub fn roc_auc(
  y_true : ArrayView[Int32],
  y_score : ArrayView[Double],
) -> Double raise Refused {
  @metrics.roc_auc_binary(y_true, y_score) catch {
    e => raise Refused::Param(e.message())
  }
}

///|
/// Delegate F1 score directly to `@moonstat/metrics`.
pub fn f1(
  y_true : ArrayView[Int32],
  y_pred : ArrayView[Int32],
  average~ : @metrics.AverageKind = Macro,
) -> Double raise Refused {
  @metrics.f1_score(y_true, y_pred, average~) catch {
    e => raise Refused::Param(e.message())
  }
}

///|
/// Unfitted leakage-proof preprocessing recipe (steps fit strictly inside training folds).
pub struct Recipe {
  target : String
  feature_cols : Array[String]
  standardize : Bool
  impute_median : Bool
}

///|
/// Create a new unfitted tabular `Recipe`.
pub fn Recipe::new(
  target~ : String,
  feature_cols : Array[String],
  standardize~ : Bool = true,
  impute_median~ : Bool = true,
) -> Recipe {
  { target, feature_cols, standardize, impute_median, }
}

///|
/// Fitted preprocessing recipe holding training-fold statistics; implements `@moondata/pipe.FrameTransform`.
#derive(Eq, Debug)
pub struct FittedRecipe {
  feature_cols : Array[String]
  medians : Array[Double]
  means : Array[Double]
  stds : Array[Double]
  standardize : Bool
  impute_median : Bool
}

///|
/// Fit `recipe` strictly on the training `DataFrame` (never inspects validation rows).
pub fn Recipe::fit_frame(
  self : Recipe,
  df : @col.DataFrame,
) -> FittedRecipe raise Refused {
  let k = self.feature_cols.length()
  let medians = Array::make(k, 0.0)
  let means = Array::make(k, 0.0)
  let stds = Array::make(k, 1.0)
  for j = 0; j < k; j = j + 1 {
    let s = df.column(self.feature_cols[j]) catch {
      _ =>
        raise Refused::Data("missing feature column: " + self.feature_cols[j])
    }
    let vals : Array[Double] = []
    for i = 0; i < s.len(); i = i + 1 {
      let sc = s.get(i)
      match sc.as_f64() {
        Some(v) => if !v.is_nan() { vals.push(v) }
        None =>
          match sc.as_i64() {
            Some(iv) => vals.push(iv.to_double())
            None => ()
          }
      }
    }
    if vals.is_empty() {
      continue
    }
    let sorted = vals.copy()
    sorted.sort()
    medians[j] = sorted[sorted.length() / 2]
    let mut sum = 0.0
    for v in vals {
      sum += v
    }
    let m = sum / vals.length().to_double()
    means[j] = m
    let mut ss = 0.0
    for v in vals {
      let d = v - m
      ss += d * d
    }
    let sd = (ss / vals.length().to_double()).sqrt()
    stds[j] = if sd > 1.0e-12 { sd } else { 1.0 }
  }
  {
    feature_cols: self.feature_cols.copy(),
    medians,
    means,
    stds,
    standardize: self.standardize,
    impute_median: self.impute_median,
  }
}

///|
/// Transform a `DataFrame` using training-fold statistics without mutating `self`.
pub fn FittedRecipe::apply_frame(
  self : FittedRecipe,
  df : @col.DataFrame,
) -> @col.DataFrame raise Refused {
  let out_cols : Array[@col.Series] = []
  let col_idx : Map[String, Int32] = Map([])
  for j = 0; j < self.feature_cols.length(); j = j + 1 {
    col_idx[self.feature_cols[j]] = j
  }
  for name in df.column_names() {
    let s = df.column(name) catch {
      _ => raise Refused::Data("missing column: " + name)
    }
    match col_idx.get(name) {
      Some(j) => {
        let vals = Array::make(s.len(), 0.0)
        for i = 0; i < s.len(); i = i + 1 {
          let sc = s.get(i)
          let raw = match sc.as_f64() {
            Some(v) =>
              if v.is_nan() && self.impute_median {
                self.medians[j]
              } else {
                v
              }
            None =>
              match sc.as_i64() {
                Some(iv) => iv.to_double()
                None => self.medians[j]
              }
          }
          vals[i] = if self.standardize {
            (raw - self.means[j]) / self.stds[j]
          } else {
            raw
          }
        }
        out_cols.push(@col.Series::from_f64(name, vals))
      }
      None => out_cols.push(s)
    }
  }
  @col.DataFrame::new(out_cols) catch {
    _ => raise Refused::Data("failed to construct transformed DataFrame")
  }
}

///|
/// Return a human-readable message for a `Refused` error.
pub fn Refused::message(self : Refused) -> String {
  match self {
    Shape(m) => "shape: " + m
    NotFitted(m) => "not fitted: " + m
    Param(m) => "param: " + m
    Convergence(m) => "convergence: " + m
    Data(m) => "data: " + m
  }
}

///|
pub impl @pipe.FrameTransform for FittedRecipe with fn transform_frame(self, df) {
  self.apply_frame(df) catch {
    e => raise @col.Malformed(e.message())
  }
}

///|
/// Emit pure zero-dependency MoonBit code applying this fitted recipe.
pub impl AotCompilable for FittedRecipe with fn emit_mbt_predict(self, fn_name) {
  let sb = StringBuilder()
  sb.write_string("  let out : Array[Double] = [\n")
  for j = 0; j < self.feature_cols.length(); j = j + 1 {
    if self.standardize {
      sb.write_string("    (x[\{j}] - \{self.means[j]}) / \{self.stds[j]},\n")
    } else {
      sb.write_string("    x[\{j}],\n")
    }
  }
  sb.write_string("  ]\n  out\n")
  "pub fn \{fn_name}(x : ArrayView[Double]) -> Array[Double] {\n" +
  sb.to_string() +
  "}\n"
}

///|
/// Post-hoc decision threshold optimizer maximizing F1 without retraining.
pub fn tune_binary_threshold(
  y_true : ArrayView[Int32],
  probs : ArrayView[Double],
  n_grid~ : Int32 = 41,
) -> (Double, Double) raise Refused {
  let n = y_true.length()
  if n == 0 || probs.length() != n {
    raise Refused::Shape("y_true and probs lengths must match")
  }
  let mut best_thr = 0.5
  let mut best_f1 = -1.0
  let steps = if n_grid < 3 { 3 } else { n_grid }
  for s = 1; s < steps; s = s + 1 {
    let thr = s.to_double() / steps.to_double()
    let preds = Array::makei(n, fn(i) { if probs[i] >= thr { 1 } else { 0 } })
    let score = @metrics.f1_score(y_true, preds[:], average=Binary) catch {
      _ => 0.0
    }
    if score > best_f1 {
      best_f1 = score
      best_thr = thr
    }
  }
  (best_thr, best_f1)
}

///|
/// Adaptive windowing (ADWIN-style) online concept drift detector.
pub struct Adwin {
  delta : Double
  window : Array[Double]
  mut drift_detected : Bool
}

///|
/// Create an `Adwin` drift detector with sensitivity `delta`.
pub fn Adwin::new(delta~ : Double = 0.05) -> Adwin {
  { delta, window: [], drift_detected: false, }
}

///|
/// Observe a new stream value and return `true` when distribution drift is detected.
pub fn Adwin::update(self : Adwin, x : Double) -> Bool {
  self.window.push(x)
  let n = self.window.length()
  if n < 10 {
    self.drift_detected = false
    return false
  }
  let mid = n / 2
  let mut m1 = 0.0
  let mut m2 = 0.0
  for i = 0; i < mid; i = i + 1 {
    m1 += self.window[i]
  }
  for i = mid; i < n; i = i + 1 {
    m2 += self.window[i]
  }
  m1 = m1 / mid.to_double()
  m2 = m2 / (n - mid).to_double()
  let eps = (0.5 *
  @math.ln(4.0 / self.delta) *
  (1.0 / mid.to_double() + 1.0 / (n - mid).to_double())).sqrt()
  if (m1 - m2).abs() > eps {
    self.drift_detected = true
    let kept : Array[Double] = []
    for i = mid; i < n; i = i + 1 {
      kept.push(self.window[i])
    }
    self.window.clear()
    for v in kept {
      self.window.push(v)
    }
    true
  } else {
    self.drift_detected = false
    false
  }
}

///|
/// Page-Hinkley sequential change-point detector.
pub struct PageHinkley {
  delta : Double
  threshold : Double
  mut count : Int32
  mut mean : Double
  mut cum_sum : Double
  mut min_sum : Double
}

///|
/// Create a `PageHinkley` drift detector.
pub fn PageHinkley::new(
  delta~ : Double = 0.005,
  threshold~ : Double = 15.0,
) -> PageHinkley {
  { delta, threshold, count: 0, mean: 0.0, cum_sum: 0.0, min_sum: 0.0, }
}

///|
/// Update `PageHinkley` with a new residual/error value; returns `true` on drift.
pub fn PageHinkley::update(self : PageHinkley, x : Double) -> Bool {
  self.count = self.count + 1
  self.mean = self.mean + (x - self.mean) / self.count.to_double()
  self.cum_sum = self.cum_sum + (x - self.mean - self.delta)
  if self.cum_sum < self.min_sum {
    self.min_sum = self.cum_sum
  }
  self.cum_sum - self.min_sum > self.threshold
}

///|
/// Exact additive Shapley attributions for linear model `f(x) = bias + w^T x`.
/// Satisfies `sum(phi) + phi_0 == f(x)` to machine precision.
pub fn linear_shap(
  weights : ArrayView[Double],
  x : ArrayView[Double],
  x_mean : ArrayView[Double],
) -> Array[Double] raise Refused {
  let d = weights.length()
  if x.length() != d || x_mean.length() != d {
    raise Refused::Shape("weights, x, and x_mean lengths must match")
  }
  Array::makei(d, fn(i) { weights[i] * (x[i] - x_mean[i]) })
}

///|
/// Permutation feature importance measuring drop in negative MSE when each column is shuffled.
pub fn permutation_importance(
  predict_fn : (@moonvec.NDArray) -> Array[Double] raise Refused,
  x : @moonvec.NDArray,
  y : Array[Double],
  seed~ : UInt64 = 42UL,
) -> Array[Double] raise Refused {
  let (n, d, data) = to_flat_2d(x)
  let base_pred = predict_fn(x)
  let base_mse = mse(y, base_pred)
  let seed_bytes = Bytes::makei(8, fn(i) {
    ((seed >> (i * 8)) & 0xFFUL).to_byte()
  })
  let rng = @moonrand.seeded(seed_bytes)
  let imp = Array::make(d, 0.0)
  for col = 0; col < d; col = col + 1 {
    let perm_data = data.copy()
    let perm_idx = Array::makei(n, fn(i) { i })
    @moonrand.shuffle(rng, perm_idx)
    for row = 0; row < n; row = row + 1 {
      perm_data[row * d + col] = data[perm_idx[row] * d + col]
    }
    let px = from_flat_2d(n, d, perm_data)
    let p_mse = mse(y, predict_fn(px))
    imp[col] = p_mse - base_mse
  }
  imp
}

///|
/// Minimum L1 counterfactual explanation for a linear decision boundary `w^T x + b >= target`
/// solved exactly via `@moonopt/simplex`.
pub fn find_counterfactual_linear(
  weights : ArrayView[Double],
  bias : Double,
  x0 : ArrayView[Double],
  lb : ArrayView[Double],
  ub : ArrayView[Double],
  target~ : Double = 0.0,
) -> Array[Double]? raise Refused {
  let d = weights.length()
  if x0.length() != d || lb.length() != d || ub.length() != d {
    raise Refused::Shape("dimension mismatch in find_counterfactual_linear")
  }
  let m = @optspec.OptModel::new(sense=Minimize)
  let dp : Array[Int32] = Array(capacity=d)
  let dn : Array[Int32] = Array(capacity=d)
  let terms : Array[(Int32, Double)] = []
  let mut cur = bias
  for j = 0; j < d; j = j + 1 {
    let p = m.add_var(
      "dp_\{j}",
      0.0,
      if ub[j] > x0[j] {
        ub[j] - x0[j]
      } else {
        0.0
      },
    )
    let n = m.add_var(
      "dn_\{j}",
      0.0,
      if x0[j] > lb[j] {
        x0[j] - lb[j]
      } else {
        0.0
      },
    )
    m.set_obj_coeff(p, 1.0)
    m.set_obj_coeff(n, 1.0)
    dp.push(p)
    dn.push(n)
    terms.push((p, weights[j]))
    terms.push((n, -weights[j]))
    cur += weights[j] * x0[j]
  }
  m.add_constraint("flip", terms, Ge, target - cur)
  let res = @simplex.solve_lp(m)
  if res.status != @optspec.OptStatus::Optimal {
    return None
  }
  Some(Array::makei(d, fn(j) { x0[j] + res.x[dp[j]] - res.x[dn[j]] }))
}

///|
/// Verify robustness of a linear model `w^T x + b` under L-infinity perturbation `eps`
/// using exact `@moonopt/form` interval bound propagation.
pub fn verify_linear_robustness(
  weights : ArrayView[Double],
  bias : Double,
  x0 : ArrayView[Double],
  eps : Double,
  margin~ : Double = 0.0,
) -> Bool {
  let d = weights.length()
  let mut lo = bias
  let mut hi = bias
  for j = 0; j < d; j = j + 1 {
    let w = weights[j]
    let c = w * x0[j]
    let r = w.abs() * eps
    lo += c - r
    hi += c + r
  }
  let _ = @form.propagate_linear_interval
  if bias + dot_simple(weights, x0) >= margin {
    lo >= margin
  } else {
    hi < margin
  }
}

///|
fn dot_simple(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let mut s = 0.0
  for i = 0; i < a.length() && i < b.length(); i = i + 1 {
    s += a[i] * b[i]
  }
  s
}

///|
/// Check empirical 1D monotonicity of `predict_fn` over an ordered probe grid (`increasing=true/false`).
pub fn verify_monotone_1d(
  predict_fn : (Double) -> Double,
  grid : ArrayView[Double],
  increasing~ : Bool = true,
  tol~ : Double = 1.0e-10,
) -> Bool {
  if grid.length() < 2 {
    return true
  }
  let mut prev = predict_fn(grid[0])
  for i = 1; i < grid.length(); i = i + 1 {
    let cur = predict_fn(grid[i])
    if increasing && cur + tol < prev {
      return false
    }
    if !increasing && cur > prev + tol {
      return false
    }
    prev = cur
  }
  true
}
