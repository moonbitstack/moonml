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
