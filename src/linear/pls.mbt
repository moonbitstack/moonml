///|
/// Partial Least Squares (`PLS`) regression with `n_components` latent factors.
pub struct Pls {
  n_components : Int32
  x_mean : Array[Double]
  y_mean : Double
  coef : Array[Double]
  loadings : Array[Array[Double]]
  fitted : Bool
}

///|
/// Creates an unfitted `Pls` regressor with `n_components` latent factors.
pub fn Pls::new(n_components~ : Int32 = 2) -> Pls raise @spec.Refused {
  if n_components < 1 {
    raise @spec.Param("Pls: n_components must be >= 1")
  }
  {
    n_components,
    x_mean: [],
    y_mean: 0.0,
    coef: [],
    loadings: [],
    fitted: false,
  }
}

///|
pub impl @spec.Regressor for Pls with fn fit(self, x, y) {
  let (n, p, x_mean, y_mean, xc, yc) = center_xy(x, y)
  let k_lim = if self.n_components < p { self.n_components } else { p }
  let xk = xc.copy()
  let yk = yc.copy()
  let coef = Array::make(p, 0.0)
  let loadings : Array[Array[Double]] = []
  for _c = 0; _c < k_lim; _c = _c + 1 {
    let w = Array::make(p, 0.0)
    let mut wn = 0.0
    for j = 0; j < p; j = j + 1 {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        s += xk[i * p + j] * yk[i]
      }
      w[j] = s
      wn += s * s
    }
    if wn <= 1.0e-18 {
      break
    }
    let inv_w = 1.0 / wn.sqrt()
    for j = 0; j < p; j = j + 1 {
      w[j] *= inv_w
    }
    let t = Array::make(n, 0.0)
    let mut tt = 0.0
    for i = 0; i < n; i = i + 1 {
      let mut s = 0.0
      for j = 0; j < p; j = j + 1 {
        s += xk[i * p + j] * w[j]
      }
      t[i] = s
      tt += s * s
    }
    if tt <= 1.0e-18 {
      break
    }
    let mut q = 0.0
    for i = 0; i < n; i = i + 1 {
      q += t[i] * yk[i]
    }
    q /= tt
    let pload = Array::make(p, 0.0)
    for j = 0; j < p; j = j + 1 {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        s += xk[i * p + j] * t[i]
      }
      pload[j] = s / tt
    }
    for j = 0; j < p; j = j + 1 {
      coef[j] += w[j] * q
    }
    loadings.push(w)
    for i = 0; i < n; i = i + 1 {
      yk[i] -= t[i] * q
      for j = 0; j < p; j = j + 1 {
        xk[i * p + j] -= t[i] * pload[j]
      }
    }
  }
  let mut intercept = y_mean
  for j = 0; j < p; j = j + 1 {
    intercept -= x_mean[j] * coef[j]
  }
  {
    n_components: self.n_components,
    x_mean,
    y_mean: intercept,
    coef,
    loadings,
    fitted: true,
  }
}

///|
pub impl @spec.Regressor for Pls with fn predict(self, x) {
  if !self.fitted {
    raise @spec.NotFitted("Pls is not fitted")
  }
  linear_predict(self.coef, self.y_mean, x)
}

///|
/// Binary Gaussian Process Classifier (`GpClf`) wrapping `@moonopt/bo.ExactGp`
/// with a sigmoid link over latent regression scores.
pub struct GpClf {
  length_scale : Double
  noise : Double
  reg : GaussianProcessRegressor
  fitted : Bool
}

///|
/// Creates an unfitted `GpClf` binary classifier reusing `@moonopt/bo.ExactGp`.
pub fn GpClf::new(
  length_scale~ : Double = 1.0,
  noise~ : Double = 0.05,
) -> GpClf {
  {
    length_scale,
    noise,
    reg: GaussianProcessRegressor::new(length_scale~, noise~),
    fitted: false,
  }
}

///|
pub impl @spec.Classifier for GpClf with fn fit(self, x, y) {
  let yf = y.map(fn(lbl) { if lbl > 0 { 1.0 } else { -1.0 } })
  let reg = @spec.Regressor::fit(self.reg, x, yf)
  { length_scale: self.length_scale, noise: self.noise, reg, fitted: true, }
}

///|
pub impl @spec.Classifier for GpClf with fn predict_proba(self, x) {
  if !self.fitted {
    raise @spec.NotFitted("GpClf is not fitted")
  }
  let (mu, std) = self.reg.predict_with_std(x)
  let n = mu.length()
  let out = Array::make(n * 2, 0.0)
  for i = 0; i < n; i = i + 1 {
    let scale = (1.0 + 0.39269908169872414 * std[i] * std[i]).sqrt()
    let p1 = 1.0 / (1.0 + @math.exp(-2.0 * mu[i] / scale))
    out[i * 2] = 1.0 - p1
    out[i * 2 + 1] = p1
  }
  @spec.from_flat_2d(n, 2, out)
}

///|
pub impl @spec.Classifier for GpClf with fn predict(self, x) {
  let probs = @spec.Classifier::predict_proba(self, x)
  let (n, _, pdata) = @spec.to_flat_2d(probs)
  Array::makei(n, fn(i) { if pdata[i * 2 + 1] >= 0.5 { 1 } else { 0 } })
}
