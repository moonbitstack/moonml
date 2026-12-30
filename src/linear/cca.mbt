///|
/// Canonical Correlation Analysis (`CCA`) finding paired linear projections `(x_weights, y_weights)`
/// maximizing correlation between projected `X` and `Y`.
pub struct Cca {
  n_components : Int32
  x_mean : Array[Double]
  y_mean : Array[Double]
  x_weights : Array[Array[Double]]
  y_weights : Array[Array[Double]]
  fitted : Bool
}

///|
/// Creates an unfitted `Cca` estimator with `n_components` canonical axes.
pub fn Cca::new(n_components~ : Int32 = 1) -> Cca raise @spec.Refused {
  if n_components < 1 {
    raise @spec.Param("Cca: n_components must be >= 1")
  }
  {
    n_components,
    x_mean: [],
    y_mean: [],
    x_weights: [],
    y_weights: [],
    fitted: false,
  }
}

///|
/// Fits `Cca` on paired feature matrices `(x, y)` with equal row counts.
pub fn Cca::fit(
  self : Cca,
  x : @moonvec.NDArray,
  y : @moonvec.NDArray,
) -> Cca raise @spec.Refused {
  let (nx, px, xd) = @spec.to_flat_2d(x)
  let (ny, py, yd) = @spec.to_flat_2d(y)
  if nx != ny || nx < 2 {
    raise @spec.Shape("Cca: X and Y must share row count >= 2")
  }
  let n = nx
  let nf = n.to_double()
  let xm = Array::make(px, 0.0)
  let ym = Array::make(py, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < px; j = j + 1 {
      xm[j] += xd[i * px + j]
    }
    for j = 0; j < py; j = j + 1 {
      ym[j] += yd[i * py + j]
    }
  }
  for j = 0; j < px; j = j + 1 {
    xm[j] /= nf
  }
  for j = 0; j < py; j = j + 1 {
    ym[j] /= nf
  }
  let xk = Array::makei(n * px, fn(idx) { xd[idx] - xm[idx % px] })
  let yk = Array::makei(n * py, fn(idx) { yd[idx] - ym[idx % py] })
  let k_lim = self.n_components.min(px.min(py))
  let xws : Array[Array[Double]] = []
  let yws : Array[Array[Double]] = []
  for _c = 0; _c < k_lim; _c = _c + 1 {
    let mut u = Array::makei(n, fn(i) { yk[i * py] })
    let mut wx = Array::make(px, 0.0)
    let mut wy = Array::make(py, 0.0)
    for _it = 0; _it < 40; _it = _it + 1 {
      wx = Array::make(px, 0.0)
      let mut nx_norm = 0.0
      for j = 0; j < px; j = j + 1 {
        let mut s = 0.0
        for i = 0; i < n; i = i + 1 {
          s += xk[i * px + j] * u[i]
        }
        wx[j] = s
        nx_norm += s * s
      }
      let sx = nx_norm.sqrt().max(1.0e-12)
      for j = 0; j < px; j = j + 1 {
        wx[j] /= sx
      }
      let t = Array::makei(n, fn(i) {
        let mut s = 0.0
        for j = 0; j < px; j = j + 1 {
          s += xk[i * px + j] * wx[j]
        }
        s
      })
      wy = Array::make(py, 0.0)
      let mut ny_norm = 0.0
      for j = 0; j < py; j = j + 1 {
        let mut s = 0.0
        for i = 0; i < n; i = i + 1 {
          s += yk[i * py + j] * t[i]
        }
        wy[j] = s
        ny_norm += s * s
      }
      let sy = ny_norm.sqrt().max(1.0e-12)
      for j = 0; j < py; j = j + 1 {
        wy[j] /= sy
      }
      u = Array::makei(n, fn(i) {
        let mut s = 0.0
        for j = 0; j < py; j = j + 1 {
          s += yk[i * py + j] * wy[j]
        }
        s
      })
    }
    xws.push(wx)
    yws.push(wy)
    // Deflate X and Y along the extracted canonical scores
    let t = Array::makei(n, fn(i) {
      let mut s = 0.0
      for j = 0; j < px; j = j + 1 {
        s += xk[i * px + j] * wx[j]
      }
      s
    })
    let mut tt = 0.0
    for v in t {
      tt += v * v
    }
    tt = tt.max(1.0e-12)
    for j = 0; j < px; j = j + 1 {
      let mut p = 0.0
      for i = 0; i < n; i = i + 1 {
        p += xk[i * px + j] * t[i]
      }
      p /= tt
      for i = 0; i < n; i = i + 1 {
        xk[i * px + j] -= t[i] * p
      }
    }
    let mut uu = 0.0
    for v in u {
      uu += v * v
    }
    uu = uu.max(1.0e-12)
    for j = 0; j < py; j = j + 1 {
      let mut q = 0.0
      for i = 0; i < n; i = i + 1 {
        q += yk[i * py + j] * u[i]
      }
      q /= uu
      for i = 0; i < n; i = i + 1 {
        yk[i * py + j] -= u[i] * q
      }
    }
  }
  {
    n_components: self.n_components,
    x_mean: xm,
    y_mean: ym,
    x_weights: xws,
    y_weights: yws,
    fitted: true,
  }
}

///|
/// Project `x` into the canonical component space.
pub fn Cca::transform_x(
  self : Cca,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.NotFitted("Cca is not fitted")
  }
  let (n, px, xd) = @spec.to_flat_2d(x)
  let k = self.x_weights.length()
  let out = Array::make(n * k, 0.0)
  for i = 0; i < n; i = i + 1 {
    for c = 0; c < k; c = c + 1 {
      let mut s = 0.0
      for j = 0; j < px; j = j + 1 {
        s += (xd[i * px + j] - self.x_mean[j]) * self.x_weights[c][j]
      }
      out[i * k + c] = s
    }
  }
  @spec.from_flat_2d(n, k, out)
}
