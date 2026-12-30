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
/// Records the feature dimension seen during fitting.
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
/// Expands input rows into polynomial and pairwise interaction features.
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
fn yj_inverse(y : Double, lam : Double) -> Double {
  if y >= 0.0 {
    if lam.abs() < 1.0e-8 {
      @math.exp(y) - 1.0
    } else {
      @math.pow(y * lam + 1.0, 1.0 / lam) - 1.0
    }
  } else if (2.0 - lam).abs() < 1.0e-8 {
    1.0 - @math.exp(-y)
  } else {
    1.0 - @math.pow(-(2.0 - lam) * y + 1.0, 1.0 / (2.0 - lam))
  }
}

///|
fn yj_log_likelihood(col : Array[Double], lam : Double) -> Double {
  let n = col.length().to_double()
  let mut sum_y = 0.0
  let mut log_jac = 0.0
  let transformed = Array::make(col.length(), 0.0)
  for i = 0; i < col.length(); i = i + 1 {
    let x = col[i]
    let y = yj_forward(x, lam)
    transformed[i] = y
    sum_y += y
    if x >= 0.0 {
      log_jac += (lam - 1.0) * @math.ln(x + 1.0)
    } else {
      log_jac += (1.0 - lam) * @math.ln(-x + 1.0)
    }
  }
  let mean = sum_y / n
  let mut ss = 0.0
  for y in transformed {
    let d = y - mean
    ss += d * d
  }
  let variance = (ss / n).max(1.0e-18)
  -0.5 * n * @math.ln(variance) + log_jac
}

///|
/// Construct a `PowerTransformer` with fixed per-column exponent `lambda`.
pub fn PowerTransformer::new(lambdas : Array[Double]) -> PowerTransformer {
  { lambdas, }
}

///|
/// Fit optimal per-column Yeo-Johnson `lambda` values by maximum likelihood grid search + golden-section refinement.
pub fn PowerTransformer::fit(
  _self : PowerTransformer,
  x : @moonvec.NDArray,
) -> PowerTransformer raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let lambdas = Array::make(d, 1.0)
  for j = 0; j < d; j = j + 1 {
    let col = Array::makei(n, fn(i) { data[i * d + j] })
    let mut best_l = 1.0
    let mut best_ll = -1.0e300
    for s = -20; s <= 40; s = s + 1 {
      let lam = s.to_double() * 0.1
      let ll = yj_log_likelihood(col, lam)
      if ll > best_ll {
        best_ll = ll
        best_l = lam
      }
    }
    // Golden-section refinement around best grid point
    let mut a = best_l - 0.1
    let mut b = best_l + 0.1
    let phi = 0.6180339887498949
    let mut c = b - phi * (b - a)
    let mut d_pt = a + phi * (b - a)
    let mut fc = yj_log_likelihood(col, c)
    let mut fd = yj_log_likelihood(col, d_pt)
    for _it = 0; _it < 24; _it = _it + 1 {
      if fc < fd {
        a = c
        c = d_pt
        fc = fd
        d_pt = a + phi * (b - a)
        fd = yj_log_likelihood(col, d_pt)
      } else {
        b = d_pt
        d_pt = c
        fd = fc
        c = b - phi * (b - a)
        fc = yj_log_likelihood(col, c)
      }
    }
    lambdas[j] = 0.5 * (a + b)
  }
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

///|
/// Invert Yeo-Johnson transformation column-wise back to original feature scale.
pub fn PowerTransformer::inverse_transform(
  self : PowerTransformer,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let out = Array::makei(n * d, fn(idx) {
    let j = idx % d
    let lam = if j < self.lambdas.length() { self.lambdas[j] } else { 0.5 }
    yj_inverse(data[idx], lam)
  })
  @spec.from_flat_2d(n, d, out)
}

///|
pub impl @spec.Transformer for PowerTransformer with fn fit(self, x) {
  self.fit(x)
}

///|
pub impl @spec.Transformer for PowerTransformer with fn transform(self, x) {
  self.transform(x)
}
