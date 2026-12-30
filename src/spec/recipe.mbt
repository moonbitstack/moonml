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
#derive(Eq, @debug.Debug)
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
/// Serialize a `FittedRecipe` to strict JSON via `@moonjson`.
pub fn FittedRecipe::to_json_str(self : FittedRecipe) -> String {
  let obj : Map[String, @json.Json] = Map([])
  obj["version"] = @json.Json::number(1.0)
  obj["feature_cols"] = @json.Json::array(
    self.feature_cols.map(fn(s) { @json.Json::string(s) }),
  )
  obj["medians"] = @json.Json::array(
    self.medians.map(fn(v) { @json.Json::number(v) }),
  )
  obj["means"] = @json.Json::array(
    self.means.map(fn(v) { @json.Json::number(v) }),
  )
  obj["stds"] = @json.Json::array(
    self.stds.map(fn(v) { @json.Json::number(v) }),
  )
  obj["standardize"] = @json.Json::boolean(self.standardize)
  obj["impute_median"] = @json.Json::boolean(self.impute_median)
  @moonjson.dumps(@json.Json::object(obj), sort=true)
}

///|
/// Deserialize a `FittedRecipe` from strict JSON via `@moonjson` (`flavor=@moonjson.strict`).
pub fn FittedRecipe::from_json_str(raw : String) -> FittedRecipe raise Refused {
  let parsed = @moonjson.loads(raw, flavor=@moonjson.strict) catch {
    e => raise Refused::Data("invalid recipe json: " + @debug.to_string(e))
  }
  let cols_json = @moonjson.get_array(parsed, "feature_cols").unwrap_or([])
  let medians_json = @moonjson.get_array(parsed, "medians").unwrap_or([])
  let means_json = @moonjson.get_array(parsed, "means").unwrap_or([])
  let stds_json = @moonjson.get_array(parsed, "stds").unwrap_or([])
  let k = cols_json.length()
  if k == 0 ||
    medians_json.length() != k ||
    means_json.length() != k ||
    stds_json.length() != k {
    raise Refused::Data("recipe json array length mismatch")
  }
  let feature_cols : Array[String] = []
  let medians : Array[Double] = []
  let means : Array[Double] = []
  let stds : Array[Double] = []
  for j = 0; j < k; j = j + 1 {
    let name = @moonjson.as_string(cols_json[j]).unwrap_or("")
    if name == "" {
      raise Refused::Data("recipe json empty column name")
    }
    feature_cols.push(name)
    medians.push(@moonjson.as_double(medians_json[j]).unwrap_or(0.0))
    means.push(@moonjson.as_double(means_json[j]).unwrap_or(0.0))
    stds.push(@moonjson.as_double(stds_json[j]).unwrap_or(1.0))
  }
  {
    feature_cols,
    medians,
    means,
    stds,
    standardize: @moonjson.get_bool_or(parsed, "standardize", true),
    impute_median: @moonjson.get_bool_or(parsed, "impute_median", true),
  }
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
