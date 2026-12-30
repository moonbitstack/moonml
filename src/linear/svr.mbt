///|
/// Kernel Support Vector Regressor (epsilon-insensitive dual solved by coordinate ascent).
pub struct SVR {
  c : Double
  eps : Double
  kernel : Kernel
  max_iter : Int32
  coef_dual : Array[Double]
  x_train : Array[Double]
  n_train : Int32
  in_dim : Int32
  b : Double
  fitted : Bool
}

///|
/// Creates an unfitted kernel SVM regressor with penalty `c`, epsilon tube `eps`, `kernel` and iteration cap.
pub fn SVR::new(
  c~ : Double = 1.0,
  eps~ : Double = 0.1,
  kernel~ : Kernel = Kernel::Rbf(0.5),
  max_iter~ : Int32 = 250,
) -> SVR raise @spec.Refused {
  if c <= 0.0 || eps < 0.0 || max_iter <= 0 {
    raise @spec.Refused::Param("SVR: invalid hyperparameters")
  }
  {
    c,
    eps,
    kernel,
    max_iter,
    coef_dual: [],
    x_train: [],
    n_train: 0,
    in_dim: 0,
    b: 0.0,
    fitted: false,
  }
}

///|
pub fn SVR::fit(
  self : SVR,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> SVR raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n != y.length() || n == 0 {
    raise @spec.Refused::Shape("SVR::fit: invalid X/y")
  }
  let kmat = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = i; j < n; j = j + 1 {
      let kv = eval_kernel(self.kernel, data, i * d, data, j * d, d)
      kmat[i * n + j] = kv
      kmat[j * n + i] = kv
    }
  }
  let beta = Array::make(n, 0.0)
  let mut y_mean = 0.0
  for v in y {
    y_mean += v
  }
  y_mean /= n.to_double()
  let mut b = y_mean
  for _it = 0; _it < self.max_iter; _it = _it + 1 {
    for i = 0; i < n; i = i + 1 {
      let mut pred = b
      for k = 0; k < n; k = k + 1 {
        pred += beta[k] * kmat[k * n + i]
      }
      let residual = y[i] - pred
      let kii = kmat[i * n + i] + 1.0e-12
      let step = if residual > self.eps {
        (residual - self.eps) / kii
      } else if residual < -self.eps {
        (residual + self.eps) / kii
      } else {
        0.0
      }
      let mut nb = beta[i] + step
      if nb > self.c {
        nb = self.c
      } else if nb < -self.c {
        nb = -self.c
      }
      beta[i] = nb
    }
    let mut bsum = 0.0
    for i = 0; i < n; i = i + 1 {
      let mut f = 0.0
      for k = 0; k < n; k = k + 1 {
        f += beta[k] * kmat[k * n + i]
      }
      bsum += y[i] - f
    }
    b = bsum / n.to_double()
  }
  {
    c: self.c,
    eps: self.eps,
    kernel: self.kernel,
    max_iter: self.max_iter,
    coef_dual: beta,
    x_train: data.copy(),
    n_train: n,
    in_dim: d,
    b,
    fitted: true,
  }
}

///|
pub fn SVR::predict(
  self : SVR,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("SVR is not fitted")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  if d != self.in_dim {
    raise @spec.Refused::Shape("SVR: feature dimension mismatch")
  }
  let out = Array::make(n, self.b)
  for i = 0; i < n; i = i + 1 {
    let mut s = self.b
    for k = 0; k < self.n_train; k = k + 1 {
      s += self.coef_dual[k] *
        eval_kernel(self.kernel, self.x_train, k * d, data, i * d, d)
    }
    out[i] = s
  }
  out
}

///|
pub impl @spec.Regressor for SVR with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for SVR with fn predict(self, x) {
  self.predict(x)
}

///|
/// Random Fourier feature approximation for the RBF kernel (`Rahimi & Recht`).
pub struct RbfFeature {
  gamma : Double
  n_components : Int32
  seed : UInt64
  weights : Array[Double]
  offsets : Array[Double]
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates an `RbfFeature` map approximating `exp(-gamma ||x - y||^2)`.
pub fn RbfFeature::new(
  gamma~ : Double = 0.5,
  n_components~ : Int32 = 32,
  seed~ : UInt64 = 42UL,
) -> RbfFeature raise @spec.Refused {
  if gamma <= 0.0 || n_components <= 0 {
    raise @spec.Refused::Param("RbfFeature: invalid gamma or n_components")
  }
  {
    gamma,
    n_components,
    seed,
    weights: [],
    offsets: [],
    in_dim: 0,
    fitted: false,
  }
}

///|
pub impl @spec.Transformer for RbfFeature with fn fit(self, x) {
  let (_, d) = @spec.shape2d(x)
  let sb = Bytes::makei(8, fn(i) { ((self.seed >> (i * 8)) & 0xFFUL).to_byte() })
  let rng = @moonrand.seeded(sb)
  let sigma = (2.0 * self.gamma).sqrt()
  let weights = Array::makei(d * self.n_components, fn(_) {
    @moonrand.normalvariate(rng, mu=0.0, sigma~)
  })
  let offsets = Array::makei(self.n_components, fn(_) {
    @moonrand.random(rng) * 2.0 * @math.PI
  })
  {
    gamma: self.gamma,
    n_components: self.n_components,
    seed: self.seed,
    weights,
    offsets,
    in_dim: d,
    fitted: true,
  }
}

///|
pub impl @spec.Transformer for RbfFeature with fn transform(self, x) {
  if !self.fitted {
    raise @spec.Refused::NotFitted("RbfFeature is not fitted")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  if d != self.in_dim {
    raise @spec.Refused::Shape("RbfFeature: feature dimension mismatch")
  }
  let m = self.n_components
  let scale = (2.0 / m.to_double()).sqrt()
  let out = Array::make(n * m, 0.0)
  for i = 0; i < n; i = i + 1 {
    for k = 0; k < m; k = k + 1 {
      let mut dot = self.offsets[k]
      for j = 0; j < d; j = j + 1 {
        dot += data[i * d + j] * self.weights[j * m + k]
      }
      out[i * m + k] = scale * @math.cos(dot)
    }
  }
  @spec.from_flat_2d(n, m, out)
}
