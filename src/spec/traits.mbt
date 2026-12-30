///|
/// Errors raised by moonml when inputs violate a precondition or an estimator is used before fitting.
#derive(Eq, @debug.Debug)
pub(all) suberror Refused {
  Shape(String)
  NotFitted(String)
  Param(String)
  Convergence(String)
  Data(String)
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
/// Map a `Refused` error into its canonical `@moonward.ErrorClass`.
pub fn Refused::error_class(self : Refused) -> @moonward.ErrorClass {
  match self {
    Convergence(_) => @moonward.ErrorClass::Broken
    _ => @moonward.ErrorClass::Refused
  }
}

///|
pub impl @moonward.ErrorClassified for Refused with fn error_class(self) {
  self.error_class()
}

///|
/// Checks that `x` is a non-empty 2-D array and returns `(rows, cols)`.
pub fn shape2d(x : @moonvec.NDArray) -> (Int32, Int32) raise Refused {
  let sh = x.shape()
  if sh.length() != 2 || sh[0] <= 0 || sh[1] <= 0 {
    raise Refused::Shape("expected non-empty 2D NDArray")
  }
  (sh[0], sh[1])
}

///|
/// Flattens a 2-D array into `(rows, cols, data)` with row-major storage.
pub fn to_flat_2d(
  x : @moonvec.NDArray,
) -> (Int32, Int32, Array[Double]) raise Refused {
  let (r, c) = shape2d(x)
  let data = x.to_doubles() catch {
    _ => raise Refused::Shape("moonvec to_doubles error")
  }
  (r, c, data)
}

///|
/// Builds a 2-D array of shape `rows × cols` from row-major `data`.
pub fn from_flat_2d(
  rows : Int32,
  cols : Int32,
  data : Array[Double],
) -> @moonvec.NDArray raise Refused {
  if rows <= 0 || cols <= 0 {
    raise Refused::Shape("rows and cols must be positive")
  }
  if data.length() != rows * cols {
    raise Refused::Shape("data length does not match rows * cols")
  }
  let arr = @moonvec.array(data) catch {
    _ => raise Refused::Shape("moonvec array error")
  }
  @moonvec.reshape(arr, [rows, cols]) catch {
    _ => raise Refused::Shape("moonvec reshape error")
  }
}

///|
/// Creates a `rows × cols` matrix filled with `0.0`.
pub fn matrix_zeros(
  rows : Int32,
  cols : Int32,
) -> @moonvec.NDArray raise Refused {
  if rows <= 0 || cols <= 0 {
    raise Refused::Shape("rows and cols must be positive")
  }
  from_flat_2d(rows, cols, Array::make(rows * cols, 0.0))
}

///|
/// Builds a 2-D array from an array of equal-length rows.
pub fn matrix_from_rows(
  rows : Array[Array[Double]],
) -> @moonvec.NDArray raise Refused {
  let r = rows.length()
  if r == 0 {
    raise Refused::Shape("empty row array")
  }
  let c = rows[0].length()
  if c == 0 {
    raise Refused::Shape("empty feature row")
  }
  let data : Array[Double] = []
  for i = 0; i < r; i = i + 1 {
    if rows[i].length() != c {
      raise Refused::Shape("ragged rows in matrix_from_rows")
    }
    for j = 0; j < c; j = j + 1 {
      data.push(rows[i][j])
    }
  }
  from_flat_2d(r, c, data)
}

///|
/// Reads element `(r, c)` from a 2-D array.
pub fn get2d(
  x : @moonvec.NDArray,
  r : Int32,
  c : Int32,
) -> Double raise Refused {
  let (_, cols, data) = to_flat_2d(x)
  data[r * cols + c]
}

///|
/// Selects the given row indices from `x`, preserving their order.
pub fn subset_rows(
  x : @moonvec.NDArray,
  indices : Array[Int32],
) -> @moonvec.NDArray raise Refused {
  let (_, cols, data) = to_flat_2d(x)
  let out : Array[Double] = []
  for idx in indices {
    let base = idx * cols
    for j = 0; j < cols; j = j + 1 {
      out.push(data[base + j])
    }
  }
  from_flat_2d(indices.length(), cols, out)
}

///|
/// Extracts numeric columns named by `cols` from a `DataFrame` into a 2-D array.
pub fn matrix_from_dataframe(
  df : @col.DataFrame,
  cols : Array[String],
) -> @moonvec.NDArray raise Refused {
  if cols.length() == 0 {
    raise Refused::Data("empty column list")
  }
  let series_list : Array[@col.Series] = []
  for name in cols {
    let s = df.column(name) catch {
      _ => raise Refused::Data("missing column: " + name)
    }
    series_list.push(s)
  }
  let n = series_list[0].len()
  let c = series_list.length()
  let data : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < c; j = j + 1 {
      let sc = series_list[j].get(i)
      match sc.as_f64() {
        Some(v) => data.push(v)
        None =>
          match sc.as_i64() {
            Some(iv) => data.push(iv.to_double())
            None => raise Refused::Data("non-numeric cell in DataFrame")
          }
      }
    }
  }
  from_flat_2d(n, c, data)
}

///|
/// Open trait for regression estimators that learn from `NDArray` features and `Array[Double]` targets.
pub(open) trait Regressor {
  fn fit(Self, @moonvec.NDArray, Array[Double]) -> Self raise Refused
  fn predict(Self, @moonvec.NDArray) -> Array[Double] raise Refused
}

///|
/// Open trait for classifiers exposing hard labels and class probabilities.
pub(open) trait Classifier {
  fn fit(Self, @moonvec.NDArray, Array[Int32]) -> Self raise Refused
  fn predict(Self, @moonvec.NDArray) -> Array[Int32] raise Refused
  fn predict_proba(Self, @moonvec.NDArray) -> @moonvec.NDArray raise Refused
}

///|
/// Open trait for feature transformers fitted without a target.
pub(open) trait Transformer {
  fn fit(Self, @moonvec.NDArray) -> Self raise Refused
  fn transform(Self, @moonvec.NDArray) -> @moonvec.NDArray raise Refused
}

///|
/// Open trait for streaming/online estimators supporting single-pass incremental updates.
pub(open) trait Online {
  fn partial_fit(Self, @moonvec.NDArray, Array[Double]) -> Self raise Refused
}

///|
/// Open trait for unsupervised clustering estimators returning integer cluster IDs.
pub(open) trait Clusterer {
  fn fit_predict(Self, @moonvec.NDArray) -> Array[Int32] raise Refused
}

///|
/// Open trait for anomaly/outlier detectors exposing continuous scores and binary predictions.
pub(open) trait Outlier {
  fn fit_outlier(Self, @moonvec.NDArray) -> Self raise Refused
  fn score_samples(Self, @moonvec.NDArray) -> Array[Double] raise Refused
}

///|
/// Computes mean squared error between equal-length `y_true` and `y_pred` via `@moonstat/metrics`.
pub fn mse(
  y_true : Array[Double],
  y_pred : Array[Double],
) -> Double raise Refused {
  @metrics.mse(y_true[:], y_pred[:]) catch {
    e => raise Refused::Shape(e.message())
  }
}

///|
/// Computes mean absolute error between equal-length `y_true` and `y_pred` via `@moonstat/metrics`.
pub fn mae(
  y_true : Array[Double],
  y_pred : Array[Double],
) -> Double raise Refused {
  @metrics.mae(y_true[:], y_pred[:]) catch {
    e => raise Refused::Shape(e.message())
  }
}

///|
/// Computes the coefficient of determination `R²` via `@moonstat/metrics`.
pub fn r2_score(
  y_true : Array[Double],
  y_pred : Array[Double],
) -> Double raise Refused {
  @metrics.r2_score(y_true[:], y_pred[:]) catch {
    e => raise Refused::Shape(e.message())
  }
}

///|
/// Computes the fraction of matching labels between `y_true` and `y_pred` via `@moonstat/metrics`.
pub fn accuracy_score(
  y_true : Array[Int32],
  y_pred : Array[Int32],
) -> Double raise Refused {
  @metrics.accuracy(y_true[:], y_pred[:]) catch {
    e => raise Refused::Shape(e.message())
  }
}

///|
/// Splits `n` indices into `k` shuffled train/validation folds via `@moondata/split`.
pub fn kfold_split(
  n : Int32,
  k : Int32,
  seed~ : Int32 = 42,
) -> Array[(Array[Int32], Array[Int32])] raise Refused {
  let folds = @split.k_fold(n, n_splits=k, shuffle=true, seed=seed.to_uint64()) catch {
    e => raise Refused::Param(e.message())
  }
  folds.map(fn(f) { (f.train, f.val) })
}

///|
/// Chains a transformer with a regressor: the transformer is fitted first and its output feeds the regressor.
pub struct Pipeline[T, R] {
  transformer : T
  regressor : R
}

///|
/// Creates a pipeline from an unfitted transformer and regressor.
pub fn[T, R] Pipeline::new(transformer : T, regressor : R) -> Pipeline[T, R] {
  Pipeline::{ transformer, regressor, }
}

///|
/// Fits the transformer and regressor in sequence on `(x, y)`.
pub fn[T : Transformer, R : Regressor] Pipeline::fit(
  self : Pipeline[T, R],
  x : @moonvec.NDArray,
  y : Array[Double],
) -> Pipeline[T, R] raise Refused {
  let ft = T::fit(self.transformer, x)
  let xt = T::transform(ft, x)
  let fr = R::fit(self.regressor, xt, y)
  Pipeline::{ transformer: ft, regressor: fr, }
}

///|
/// Applies the fitted transformer and predicts targets with the fitted regressor.
pub fn[T : Transformer, R : Regressor] Pipeline::predict(
  self : Pipeline[T, R],
  x : @moonvec.NDArray,
) -> Array[Double] raise Refused {
  let xt = T::transform(self.transformer, x)
  R::predict(self.regressor, xt)
}
