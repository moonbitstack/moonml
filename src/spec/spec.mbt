///|
#derive(Eq, @debug.Debug)
pub(all) suberror Refused {
  Shape(String)
  NotFitted(String)
  Param(String)
  Convergence(String)
  Data(String)
}

///|
pub(all) struct Matrix {
  rows : Int32
  cols : Int32
  data : Array[Double]
}

///|
pub fn Matrix::new(
  rows : Int32,
  cols : Int32,
  data : Array[Double],
) -> Matrix raise Refused {
  if rows <= 0 || cols <= 0 {
    raise Refused::Shape("rows and cols must be positive")
  }
  if data.length() != rows * cols {
    raise Refused::Shape("data length does not match rows * cols")
  }
  Matrix::{ rows, cols, data: data.copy(), }
}

///|
pub fn Matrix::zeros(rows : Int32, cols : Int32) -> Matrix raise Refused {
  if rows <= 0 || cols <= 0 {
    raise Refused::Shape("rows and cols must be positive")
  }
  Matrix::{ rows, cols, data: Array::make(rows * cols, 0.0), }
}

///|
pub fn Matrix::from_rows(rows : Array[Array[Double]]) -> Matrix raise Refused {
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
      raise Refused::Shape("ragged rows in Matrix::from_rows")
    }
    for j = 0; j < c; j = j + 1 {
      data.push(rows[i][j])
    }
  }
  Matrix::{ rows: r, cols: c, data, }
}

///|
pub fn Matrix::get(self : Matrix, r : Int32, c : Int32) -> Double {
  self.data[r * self.cols + c]
}

///|
pub fn Matrix::set(self : Matrix, r : Int32, c : Int32, v : Double) -> Unit {
  self.data[r * self.cols + c] = v
}

///|
pub fn Matrix::row(self : Matrix, r : Int32) -> Array[Double] {
  let out : Array[Double] = []
  let base = r * self.cols
  for j = 0; j < self.cols; j = j + 1 {
    out.push(self.data[base + j])
  }
  out
}

///|
pub fn Matrix::subset_rows(
  self : Matrix,
  indices : Array[Int32],
) -> Matrix raise Refused {
  let rows : Array[Array[Double]] = []
  for idx in indices {
    rows.push(self.row(idx))
  }
  Matrix::from_rows(rows)
}

///|
pub fn Matrix::to_ndarray(self : Matrix) -> @moonvec.NDArray raise Refused {
  let arr = @moonvec.array(self.data) catch {
    _ => raise Refused::Shape("moonvec array error")
  }
  @moonvec.reshape(arr, [self.rows, self.cols]) catch {
    _ => raise Refused::Shape("moonvec reshape error")
  }
}

///|
pub fn Matrix::from_ndarray(nd : @moonvec.NDArray) -> Matrix raise Refused {
  let sh = nd.shape()
  if sh.length() != 2 {
    raise Refused::Shape("expected 2D NDArray")
  }
  let doubles = nd.to_doubles() catch {
    _ => raise Refused::Shape("moonvec to_doubles error")
  }
  Matrix::new(sh[0], sh[1], doubles)
}

///|
pub fn Matrix::from_dataframe(
  df : @col.DataFrame,
  cols : Array[String],
) -> Matrix raise Refused {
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
  Matrix::new(n, c, data)
}

///|
pub(open) trait Regressor {
  fn fit(Self, Matrix, Array[Double]) -> Self raise Refused
  fn predict(Self, Matrix) -> Array[Double] raise Refused
}

///|
pub(open) trait Classifier {
  fn fit(Self, Matrix, Array[Int32]) -> Self raise Refused
  fn predict(Self, Matrix) -> Array[Int32] raise Refused
  fn predict_proba(Self, Matrix) -> Matrix raise Refused
}

///|
pub(open) trait Transformer {
  fn fit(Self, Matrix) -> Self raise Refused
  fn transform(Self, Matrix) -> Matrix raise Refused
}

///|
pub struct StandardScaler {
  mean : Array[Double]
  scale : Array[Double]
  fitted : Bool
}

///|
pub fn StandardScaler::new() -> StandardScaler {
  StandardScaler::{ mean: [], scale: [], fitted: false, }
}

///|
pub fn StandardScaler::fit(
  _self : StandardScaler,
  x : Matrix,
) -> StandardScaler raise Refused {
  if x.rows <= 0 {
    raise Refused::Shape("empty matrix")
  }
  let n = x.rows.to_double()
  let mean = Array::make(x.cols, 0.0)
  let scale = Array::make(x.cols, 1.0)
  for j = 0; j < x.cols; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < x.rows; i = i + 1 {
      s += x.get(i, j)
    }
    let m = s / n
    mean[j] = m
    let mut v = 0.0
    for i = 0; i < x.rows; i = i + 1 {
      let d = x.get(i, j) - m
      v += d * d
    }
    let sd = (v / n).sqrt()
    scale[j] = if sd < 1.0e-12 { 1.0 } else { sd }
  }
  StandardScaler::{ mean, scale, fitted: true, }
}

///|
pub fn StandardScaler::transform(
  self : StandardScaler,
  x : Matrix,
) -> Matrix raise Refused {
  if !self.fitted {
    raise Refused::NotFitted("StandardScaler is not fitted")
  }
  if x.cols != self.mean.length() {
    raise Refused::Shape("feature dimension mismatch")
  }
  let out = Matrix::zeros(x.rows, x.cols)
  for i = 0; i < x.rows; i = i + 1 {
    for j = 0; j < x.cols; j = j + 1 {
      out.set(i, j, (x.get(i, j) - self.mean[j]) / self.scale[j])
    }
  }
  out
}

///|
pub fn StandardScaler::fit_transform(
  self : StandardScaler,
  x : Matrix,
) -> (StandardScaler, Matrix) raise Refused {
  let f = self.fit(x)
  let tx = f.transform(x)
  (f, tx)
}

///|
pub impl Transformer for StandardScaler with fn fit(self, x) {
  self.fit(x)
}

///|
pub impl Transformer for StandardScaler with fn transform(self, x) {
  self.transform(x)
}

///|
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
pub struct Pipeline[T, R] {
  transformer : T
  regressor : R
}

///|
pub fn[T, R] Pipeline::new(transformer : T, regressor : R) -> Pipeline[T, R] {
  Pipeline::{ transformer, regressor, }
}

///|
pub fn[T : Transformer, R : Regressor] Pipeline::fit(
  self : Pipeline[T, R],
  x : Matrix,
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
  x : Matrix,
) -> Array[Double] raise Refused {
  let xt = T::transform(self.transformer, x)
  R::predict(self.regressor, xt)
}
