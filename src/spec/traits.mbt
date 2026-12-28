///|
#derive(Eq, @debug.Debug)
pub(all) suberror Refused {
  /// Errors raised by moonml when inputs violate a precondition or an estimator is used before fitting.
  Shape(String)
  NotFitted(String)
  Param(String)
  Convergence(String)
  Data(String)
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
/// Computes mean squared error between equal-length `y_true` and `y_pred`.
pub fn mse(
  y_true : Array[Double],
  y_pred : Array[Double],
) -> Double raise Refused {
  if y_true.length() != y_pred.length() || y_true.length() == 0 {
    raise Refused::Shape("length mismatch in mse")
  }
  let mut s = 0.0
  for i = 0; i < y_true.length(); i = i + 1 {
    let d = y_true[i] - y_pred[i]
    s += d * d
  }
  s / y_true.length().to_double()
}

///|
/// Computes mean absolute error between equal-length `y_true` and `y_pred`.
pub fn mae(
  y_true : Array[Double],
  y_pred : Array[Double],
) -> Double raise Refused {
  if y_true.length() != y_pred.length() || y_true.length() == 0 {
    raise Refused::Shape("length mismatch in mae")
  }
  let mut s = 0.0
  for i = 0; i < y_true.length(); i = i + 1 {
    s += (y_true[i] - y_pred[i]).abs()
  }
  s / y_true.length().to_double()
}

///|
/// Computes the coefficient of determination `R²`; returns `1.0` for perfect predictions on a constant target.
pub fn r2_score(
  y_true : Array[Double],
  y_pred : Array[Double],
) -> Double raise Refused {
  if y_true.length() != y_pred.length() || y_true.length() == 0 {
    raise Refused::Shape("length mismatch in r2_score")
  }
  let n = y_true.length().to_double()
  let mut mean = 0.0
  for v in y_true {
    mean += v
  }
  mean /= n
  let mut ss_res = 0.0
  let mut ss_tot = 0.0
  for i = 0; i < y_true.length(); i = i + 1 {
    let d = y_true[i] - y_pred[i]
    ss_res += d * d
    let t = y_true[i] - mean
    ss_tot += t * t
  }
  if ss_tot == 0.0 {
    if ss_res == 0.0 {
      1.0
    } else {
      0.0
    }
  } else {
    1.0 - ss_res / ss_tot
  }
}

///|
/// Computes the fraction of matching labels between `y_true` and `y_pred`.
pub fn accuracy_score(
  y_true : Array[Int32],
  y_pred : Array[Int32],
) -> Double raise Refused {
  if y_true.length() != y_pred.length() || y_true.length() == 0 {
    raise Refused::Shape("length mismatch in accuracy_score")
  }
  let mut ok = 0
  for i = 0; i < y_true.length(); i = i + 1 {
    if y_true[i] == y_pred[i] {
      ok += 1
    }
  }
  ok.to_double() / y_true.length().to_double()
}

///|
/// Splits `n` indices into `k` shuffled train/validation folds with a seeded generator (default seed `42`).
pub fn kfold_split(
  n : Int32,
  k : Int32,
  seed~ : Int32 = 42,
) -> Array[(Array[Int32], Array[Int32])] raise Refused {
  if k < 2 || k > n {
    raise Refused::Param("k must be in 2..=n")
  }
  let idx = Array::makei(n, fn(i) { i })
  let seed_bytes = Bytes::makei(4, fn(i) {
    ((seed >> (i * 8)) & 0xFF).to_byte()
  })
  let rng = @moonrand.seeded(seed_bytes)
  @moonrand.shuffle(rng, idx)
  let folds : Array[(Array[Int32], Array[Int32])] = []
  for f = 0; f < k; f = f + 1 {
    let val_idx : Array[Int32] = []
    let tr_idx : Array[Int32] = []
    for i = 0; i < n; i = i + 1 {
      if i % k == f {
        val_idx.push(idx[i])
      } else {
        tr_idx.push(idx[i])
      }
    }
    folds.push((tr_idx, val_idx))
  }
  folds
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
pub fn[T : Transformer, R : Regressor] Pipeline::predict(
  self : Pipeline[T, R],
  x : @moonvec.NDArray,
) -> Array[Double] raise Refused {
  let xt = T::transform(self.transformer, x)
  R::predict(self.regressor, xt)
}
