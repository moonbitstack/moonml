///|
/// Estimator, recipe, and AutoML configuration with flat override merging via `@moonknob`.
#derive(Eq, @debug.Debug)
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
