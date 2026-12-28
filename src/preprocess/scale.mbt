///|
/// Standardises each feature column to zero mean and unit population standard deviation; constant columns keep scale `1.0`.
pub struct StandardScaler {
  mean : Array[Double]
  scale : Array[Double]
  fitted : Bool
}

///|
/// Creates an unfitted standard scaler.
pub fn StandardScaler::new() -> StandardScaler {
  StandardScaler::{ mean: [], scale: [], fitted: false, }
}

///|
pub fn StandardScaler::fit(
  _self : StandardScaler,
  x : @moonvec.NDArray,
) -> StandardScaler raise @spec.Refused {
  let (rows, cols, data) = @spec.to_flat_2d(x)
  let n = rows.to_double()
  let mean = Array::make(cols, 0.0)
  let scale = Array::make(cols, 1.0)
  for j = 0; j < cols; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < rows; i = i + 1 {
      s += data[i * cols + j]
    }
    let m = s / n
    mean[j] = m
    let mut v = 0.0
    for i = 0; i < rows; i = i + 1 {
      let d = data[i * cols + j] - m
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
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("StandardScaler is not fitted")
  }
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.mean.length() {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let out = Array::make(rows * cols, 0.0)
  for i = 0; i < rows; i = i + 1 {
    for j = 0; j < cols; j = j + 1 {
      let idx = i * cols + j
      out[idx] = (data[idx] - self.mean[j]) / self.scale[j]
    }
  }
  @spec.from_flat_2d(rows, cols, out)
}

///|
/// Fits the scaler and returns both the fitted scaler and the transformed matrix.
pub fn StandardScaler::fit_transform(
  self : StandardScaler,
  x : @moonvec.NDArray,
) -> (StandardScaler, @moonvec.NDArray) raise @spec.Refused {
  let f = self.fit(x)
  let tx = f.transform(x)
  (f, tx)
}

///|
pub impl @spec.Transformer for StandardScaler with fn fit(self, x) {
  self.fit(x)
}

///|
pub impl @spec.Transformer for StandardScaler with fn transform(self, x) {
  self.transform(x)
}

///|
/// Maps standardised rows back to the original feature space.
pub fn StandardScaler::inverse_transform(
  self : StandardScaler,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("StandardScaler is not fitted")
  }
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.mean.length() {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let out = Array::make(rows * cols, 0.0)
  for i = 0; i < rows; i = i + 1 {
    for j = 0; j < cols; j = j + 1 {
      let idx = i * cols + j
      out[idx] = data[idx] * self.scale[j] + self.mean[j]
    }
  }
  @spec.from_flat_2d(rows, cols, out)
}

///|
/// Feature scaler mapping each column linearly into `[min_val, max_val]`.
pub struct MinMaxScaler {
  min_val : Double
  max_val : Double
  data_min : Array[Double]
  data_max : Array[Double]
  fitted : Bool
}

///|
/// Creates an unfitted min-max scaler targeting `[min_val, max_val]`.
pub fn MinMaxScaler::new(
  min_val~ : Double = 0.0,
  max_val~ : Double = 1.0,
) -> MinMaxScaler raise @spec.Refused {
  if min_val >= max_val {
    raise @spec.Refused::Param("MinMaxScaler: min_val must be < max_val")
  }
  { min_val, max_val, data_min: [], data_max: [], fitted: false, }
}

///|
pub fn MinMaxScaler::fit(
  self : MinMaxScaler,
  x : @moonvec.NDArray,
) -> MinMaxScaler raise @spec.Refused {
  let (rows, cols, data) = @spec.to_flat_2d(x)
  let dmin = Array::make(cols, 0.0)
  let dmax = Array::make(cols, 0.0)
  for j = 0; j < cols; j = j + 1 {
    let mut lo = data[j]
    let mut hi = lo
    for i = 1; i < rows; i = i + 1 {
      let v = data[i * cols + j]
      if v < lo {
        lo = v
      }
      if v > hi {
        hi = v
      }
    }
    dmin[j] = lo
    dmax[j] = hi
  }
  {
    min_val: self.min_val,
    max_val: self.max_val,
    data_min: dmin,
    data_max: dmax,
    fitted: true,
  }
}

///|
pub fn MinMaxScaler::transform(
  self : MinMaxScaler,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("MinMaxScaler is not fitted")
  }
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.data_min.length() {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let span_out = self.max_val - self.min_val
  let out = Array::make(rows * cols, 0.0)
  for i = 0; i < rows; i = i + 1 {
    for j = 0; j < cols; j = j + 1 {
      let idx = i * cols + j
      let denom = self.data_max[j] - self.data_min[j]
      let unit = if denom < 1.0e-12 {
        0.0
      } else {
        (data[idx] - self.data_min[j]) / denom
      }
      out[idx] = self.min_val + unit * span_out
    }
  }
  @spec.from_flat_2d(rows, cols, out)
}

///|
/// Maps scaled rows back to the original feature range.
pub fn MinMaxScaler::inverse_transform(
  self : MinMaxScaler,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("MinMaxScaler is not fitted")
  }
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.data_min.length() {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let span_out = self.max_val - self.min_val
  let out = Array::make(rows * cols, 0.0)
  for i = 0; i < rows; i = i + 1 {
    for j = 0; j < cols; j = j + 1 {
      let idx = i * cols + j
      let denom = self.data_max[j] - self.data_min[j]
      let unit = (data[idx] - self.min_val) / span_out
      out[idx] = self.data_min[j] + unit * denom
    }
  }
  @spec.from_flat_2d(rows, cols, out)
}

///|
pub impl @spec.Transformer for MinMaxScaler with fn fit(self, x) {
  self.fit(x)
}

///|
pub impl @spec.Transformer for MinMaxScaler with fn transform(self, x) {
  self.transform(x)
}

///|
fn quantile_linear(sorted : Array[Double], q : Double) -> Double {
  let n = sorted.length()
  if n == 0 {
    return 0.0
  }
  if n == 1 {
    return sorted[0]
  }
  let pos = q * (n - 1).to_double()
  let lo = pos.to_int()
  let hi = if lo + 1 < n { lo + 1 } else { lo }
  let frac = pos - lo.to_double()
  sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

///|
/// Outlier-resistant scaler centering on the median and scaling by IQR (`Q75 - Q25`).
pub struct RobustScaler {
  center : Array[Double]
  scale : Array[Double]
  fitted : Bool
}

///|
/// Creates an unfitted robust scaler.
pub fn RobustScaler::new() -> RobustScaler {
  { center: [], scale: [], fitted: false, }
}

///|
pub fn RobustScaler::fit(
  _self : RobustScaler,
  x : @moonvec.NDArray,
) -> RobustScaler raise @spec.Refused {
  let (rows, cols, data) = @spec.to_flat_2d(x)
  let center = Array::make(cols, 0.0)
  let scale = Array::make(cols, 1.0)
  for j = 0; j < cols; j = j + 1 {
    let col = Array::makei(rows, i => data[i * cols + j])
    col.sort()
    center[j] = quantile_linear(col, 0.5)
    let iqr = quantile_linear(col, 0.75) - quantile_linear(col, 0.25)
    scale[j] = if iqr < 1.0e-12 { 1.0 } else { iqr }
  }
  { center, scale, fitted: true, }
}

///|
pub fn RobustScaler::transform(
  self : RobustScaler,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("RobustScaler is not fitted")
  }
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.center.length() {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let out = Array::make(rows * cols, 0.0)
  for i = 0; i < rows; i = i + 1 {
    for j = 0; j < cols; j = j + 1 {
      let idx = i * cols + j
      out[idx] = (data[idx] - self.center[j]) / self.scale[j]
    }
  }
  @spec.from_flat_2d(rows, cols, out)
}

///|
/// Maps scaled rows back using the learned median and scale.
pub fn RobustScaler::inverse_transform(
  self : RobustScaler,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("RobustScaler is not fitted")
  }
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.center.length() {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let out = Array::make(rows * cols, 0.0)
  for i = 0; i < rows; i = i + 1 {
    for j = 0; j < cols; j = j + 1 {
      let idx = i * cols + j
      out[idx] = data[idx] * self.scale[j] + self.center[j]
    }
  }
  @spec.from_flat_2d(rows, cols, out)
}

///|
pub impl @spec.Transformer for RobustScaler with fn fit(self, x) {
  self.fit(x)
}

///|
pub impl @spec.Transformer for RobustScaler with fn transform(self, x) {
  self.transform(x)
}

///|
/// Generates polynomial and interaction features up to `degree` (supports 1 or 2).
pub struct PolynomialFeatures {
  degree : Int32
  include_bias : Bool
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates a polynomial feature transformer of degree `degree` with optional bias column.
pub fn PolynomialFeatures::new(
  degree~ : Int32 = 2,
  include_bias~ : Bool = false,
) -> PolynomialFeatures raise @spec.Refused {
  if degree < 1 || degree > 2 {
    raise @spec.Refused::Param("PolynomialFeatures: degree must be 1 or 2")
  }
  { degree, include_bias, in_dim: 0, fitted: false, }
}

///|
pub fn PolynomialFeatures::fit(
  self : PolynomialFeatures,
  x : @moonvec.NDArray,
) -> PolynomialFeatures raise @spec.Refused {
  let (_, cols) = @spec.shape2d(x)
  {
    degree: self.degree,
    include_bias: self.include_bias,
    in_dim: cols,
    fitted: true,
  }
}

///|
pub fn PolynomialFeatures::transform(
  self : PolynomialFeatures,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("PolynomialFeatures is not fitted")
  }
  let (rows, cols, data) = @spec.to_flat_2d(x)
  if cols != self.in_dim {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let out_cols = (if self.include_bias { 1 } else { 0 }) +
    cols +
    (if self.degree == 2 { cols * (cols + 1) / 2 } else { 0 })
  let out : Array[Double] = []
  for i = 0; i < rows; i = i + 1 {
    let base = i * cols
    if self.include_bias {
      out.push(1.0)
    }
    for j = 0; j < cols; j = j + 1 {
      out.push(data[base + j])
    }
    if self.degree == 2 {
      for j = 0; j < cols; j = j + 1 {
        for k = j; k < cols; k = k + 1 {
          out.push(data[base + j] * data[base + k])
        }
      }
    }
  }
  @spec.from_flat_2d(rows, out_cols, out)
}

///|
pub impl @spec.Transformer for PolynomialFeatures with fn fit(self, x) {
  self.fit(x)
}

///|
pub impl @spec.Transformer for PolynomialFeatures with fn transform(self, x) {
  self.transform(x)
}

///|
/// Scale each feature by its maximum absolute value (`[-1, 1]` without shifting sparsity).
pub struct MaxAbsScaler {
  max_abs : Array[Double]
}

///|
/// Creates an unfitted max-absolute scaler.
pub fn MaxAbsScaler::new() -> MaxAbsScaler {
  { max_abs: [], }
}

///|
pub impl @spec.Transformer for MaxAbsScaler with fn fit(_self, x) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let ma = Array::make(d, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      let v = data[i * d + j].abs()
      if v > ma[j] {
        ma[j] = v
      }
    }
  }
  for j = 0; j < d; j = j + 1 {
    if ma[j] == 0.0 {
      ma[j] = 1.0
    }
  }
  { max_abs: ma, }
}

///|
pub impl @spec.Transformer for MaxAbsScaler with fn transform(self, x) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let out = Array::makei(n * d, fn(idx) { data[idx] / self.max_abs[idx % d] })
  @spec.from_flat_2d(n, d, out)
}

///|
/// Yeo-Johnson monotonic power transformation (sole full-stack owner reused by `moonft`).
pub struct PowerTransformer {
  lambdas : Array[Double]
}

///|
fn yj_forward(x : Double, lam : Double) -> Double {
  if x >= 0.0 {
    if lam.abs() < 1.0e-8 {
      @math.ln(x + 1.0)
    } else {
      (@math.pow(x + 1.0, lam) - 1.0) / lam
    }
  } else if (2.0 - lam).abs() < 1.0e-8 {
    -@math.ln(-x + 1.0)
  } else {
    -(@math.pow(-x + 1.0, 2.0 - lam) - 1.0) / (2.0 - lam)
  }
}

///|
/// Construct a `PowerTransformer` with fixed per-column exponent `lambda`.
pub fn PowerTransformer::new(lambdas : Array[Double]) -> PowerTransformer {
  { lambdas, }
}

///|
/// Apply Yeo-Johnson transformation column-wise across `x`.
pub fn PowerTransformer::transform(
  self : PowerTransformer,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let out = Array::makei(n * d, fn(idx) {
    let j = idx % d
    let lam = if j < self.lambdas.length() { self.lambdas[j] } else { 0.5 }
    yj_forward(data[idx], lam)
  })
  @spec.from_flat_2d(n, d, out)
}
