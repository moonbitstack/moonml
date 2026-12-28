///|
/// Pool Adjacent Violators Algorithm (PAVA) monotonic non-decreasing isotonic regression.
pub struct IsotonicRegression {
  xs_knots : Array[Double]
  ys_knots : Array[Double]
}

///|
/// Creates an unfitted isotonic regression model.
pub fn IsotonicRegression::new() -> IsotonicRegression {
  { xs_knots: [], ys_knots: [], }
}

///|
/// Fit monotonic non-decreasing step function `(xs, ys)` via exact PAVA.
pub fn IsotonicRegression::fit(
  self : IsotonicRegression,
  xs : ArrayView[Double],
  ys : ArrayView[Double],
) -> IsotonicRegression raise @spec.Refused {
  let n = xs.length()
  if n == 0 || ys.length() != n {
    raise @spec.Shape("IsotonicRegression requires matching non-empty arrays")
  }
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(a, b) {
    if xs[a] < xs[b] {
      -1
    } else if xs[a] > xs[b] {
      1
    } else {
      a.compare(b)
    }
  })
  // Block stacks: (sum_y, count, last_x)
  let block_sum : Array[Double] = []
  let block_cnt : Array[Double] = []
  let block_x : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let idx = order[i]
    block_sum.push(ys[idx])
    block_cnt.push(1.0)
    block_x.push(xs[idx])
    while block_sum.length() >= 2 {
      let m = block_sum.length()
      let m_prev = block_sum[m - 2] / block_cnt[m - 2]
      let m_last = block_sum[m - 1] / block_cnt[m - 1]
      if m_prev > m_last {
        let s = block_sum.pop().unwrap()
        let c = block_cnt.pop().unwrap()
        let lx = block_x.pop().unwrap()
        block_sum[m - 2] += s
        block_cnt[m - 2] += c
        block_x[m - 2] = lx
      } else {
        break
      }
    }
  }
  let knots_y = Array::makei(block_sum.length(), fn(i) {
    block_sum[i] / block_cnt[i]
  })
  let _ = self
  { xs_knots: block_x, ys_knots: knots_y, }
}

///|
/// Predict piecewise-constant monotonic values for query points `xs`.
pub fn IsotonicRegression::predict(
  self : IsotonicRegression,
  xs : ArrayView[Double],
) -> Array[Double] raise @spec.Refused {
  if self.ys_knots.is_empty() {
    raise @spec.NotFitted("IsotonicRegression not fitted")
  }
  Array::makei(xs.length(), fn(i) {
    let q = xs[i]
    let mut val = self.ys_knots[0]
    for k = 0; k < self.xs_knots.length(); k = k + 1 {
      val = self.ys_knots[k]
      if q <= self.xs_knots[k] {
        break
      }
    }
    val
  })
}

///|
/// Exact quantile linear regression (`min sum rho_q(y_i - x_i^T b - b0)`) solved via `@moonopt/simplex`.
pub struct QuantileRegressor {
  quantile : Double
  weights : Array[Double]
  bias : Double
}

///|
/// Creates an unfitted quantile regressor targeting the given `quantile` level.
pub fn QuantileRegressor::new(
  quantile~ : Double = 0.5,
) -> QuantileRegressor raise @spec.Refused {
  if quantile <= 0.0 || quantile >= 1.0 {
    raise @spec.Param("QuantileRegressor quantile must be in (0, 1)")
  }
  { quantile, weights: [], bias: 0.0, }
}

///|
pub impl @spec.Regressor for QuantileRegressor with fn fit(self, x, y) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let m = @optspec.OptModel::new(sense=Minimize)
  let wp : Array[Int32] = Array(capacity=d)
  let wn : Array[Int32] = Array(capacity=d)
  for j = 0; j < d; j = j + 1 {
    wp.push(m.add_var("wp_\{j}", 0.0, 1.0e9))
    wn.push(m.add_var("wn_\{j}", 0.0, 1.0e9))
  }
  let bp = m.add_var("bp", 0.0, 1.0e9)
  let bn = m.add_var("bn", 0.0, 1.0e9)
  for i = 0; i < n; i = i + 1 {
    let up = m.add_var("up_\{i}", 0.0, 1.0e9)
    let un = m.add_var("un_\{i}", 0.0, 1.0e9)
    m.set_obj_coeff(up, self.quantile)
    m.set_obj_coeff(un, 1.0 - self.quantile)
    let terms : Array[(Int32, Double)] = [
      (bp, 1.0),
      (bn, -1.0),
      (up, 1.0),
      (un, -1.0),
    ]
    for j = 0; j < d; j = j + 1 {
      let val = data[i * d + j]
      terms.push((wp[j], val))
      terms.push((wn[j], -val))
    }
    m.add_constraint("q_\{i}", terms, Eq, y[i])
  }
  let res = @simplex.solve_lp(m)
  if res.status != @optspec.OptStatus::Optimal {
    raise @spec.Convergence("QuantileRegressor LP did not converge")
  }
  let w = Array::makei(d, fn(j) { res.x[wp[j]] - res.x[wn[j]] })
  let b = res.x[bp] - res.x[bn]
  { quantile: self.quantile, weights: w, bias: b, }
}

///|
pub impl @spec.Regressor for QuantileRegressor with fn predict(self, x) {
  let (n, d, data) = @spec.to_flat_2d(x)
  Array::makei(n, fn(i) {
    let mut s = self.bias
    for j = 0; j < d; j = j + 1 {
      s += data[i * d + j] * self.weights[j]
    }
    s
  })
}

///|
/// Tweedie GLM regressor delegating exponential dispersion variance and deviance directly to `@moonstat/glm`.
pub struct TweedieRegressor {
  var_power : Double
  params : Array[Double]
}

///|
/// Creates an unfitted Tweedie GLM regressor with variance power `var_power`.
pub fn TweedieRegressor::new(
  var_power~ : Double = 1.5,
) -> TweedieRegressor raise @spec.Refused {
  if var_power > 0.0 && var_power < 1.0 {
    raise @spec.Param("TweedieRegressor var_power invalid in (0, 1)")
  }
  { var_power, params: [], }
}

///|
pub impl @spec.Regressor for TweedieRegressor with fn fit(self, x, y) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let rows : Array[Array[Double]] = Array::makei(n, fn(i) {
    let r = Array::make(d + 1, 1.0)
    for j = 0; j < d; j = j + 1 {
      r[j + 1] = data[i * d + j]
    }
    r
  })
  let fam = @glm.TweedieFamily::new(var_power=self.var_power) catch {
    e => raise @spec.Param(e.message())
  }
  let lnk = @glm.LogLink::new()
  let fit = @glm.fit_glm(rows, y[:], fam, lnk) catch {
    e => raise @spec.Convergence(e.message())
  }
  { var_power: self.var_power, params: fit.params, }
}

///|
pub impl @spec.Regressor for TweedieRegressor with fn predict(self, x) {
  let (n, d, data) = @spec.to_flat_2d(x)
  Array::makei(n, fn(i) {
    let mut eta = self.params[0]
    for j = 0; j < d; j = j + 1 {
      eta += data[i * d + j] * self.params[j + 1]
    }
    @math.exp(eta)
  })
}

///|
/// Gaussian Process regressor wrapping `@moonopt/bo.ExactGp` directly (zero duplicate GP kernel code).
pub struct GaussianProcessRegressor {
  length_scale : Double
  noise : Double
  gp : @bo.ExactGp?
}

///|
/// Creates an unfitted Gaussian process regressor with RBF `length_scale` and observation `noise`.
pub fn GaussianProcessRegressor::new(
  length_scale~ : Double = 1.0,
  noise~ : Double = 1.0e-5,
) -> GaussianProcessRegressor {
  { length_scale, noise, gp: None, }
}

///|
pub impl @spec.Regressor for GaussianProcessRegressor with fn fit(self, x, y) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let rows : Array[Array[Double]] = Array::makei(n, fn(i) {
    Array::makei(d, fn(j) { data[i * d + j] })
  })
  let engine = @bo.ExactGp::new(
    @bo.Matern52Kernel::new(length_scale=self.length_scale),
    noise=self.noise,
  )
  @bo.Surrogate::fit(engine, rows, y[:]) catch {
    e => raise @spec.Convergence(e.message())
  }
  { length_scale: self.length_scale, noise: self.noise, gp: Some(engine), }
}

///|
/// Predict posterior means and standard deviations `(means, stds)`.
pub fn GaussianProcessRegressor::predict_with_std(
  self : GaussianProcessRegressor,
  x : @moonvec.NDArray,
) -> (Array[Double], Array[Double]) raise @spec.Refused {
  let engine = match self.gp {
    Some(e) => e
    None => raise @spec.NotFitted("GaussianProcessRegressor not fitted")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  let means = Array::make(n, 0.0)
  let stds = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let row = Array::makei(d, fn(j) { data[i * d + j] })
    let (mu, sg) = @bo.Surrogate::predict(engine, row[:]) catch {
      e => raise @spec.Convergence(e.message())
    }
    means[i] = mu
    stds[i] = sg
  }
  (means, stds)
}

///|
pub impl @spec.Regressor for GaussianProcessRegressor with fn predict(self, x) {
  let (means, _) = self.predict_with_std(x)
  means
}

///|
/// Graph-based semi-supervised label propagation reusing `@neighbors.knn_graph` (`-1` marks unlabeled rows).
pub fn label_spreading(
  x : @moonvec.NDArray,
  y : ArrayView[Int32],
  n_classes~ : Int32,
  k~ : Int32 = 3,
  alpha~ : Double = 0.5,
  max_iter~ : Int32 = 30,
) -> Array[Int32] raise @spec.Refused {
  let g = @neighbors.knn_graph(x, k~)
  let n = g.n
  let y0 : Array[Array[Double]] = Array::makei(n, fn(i) {
    let row = Array::make(n_classes, 0.0)
    if i < y.length() && y[i] >= 0 && y[i] < n_classes {
      row[y[i]] = 1.0
    }
    row
  })
  let mut f = y0.copy()
  for _it = 0; _it < max_iter; _it = _it + 1 {
    let nf : Array[Array[Double]] = Array::makei(n, fn(i) {
      let row = Array::make(n_classes, 0.0)
      for c = 0; c < n_classes; c = c + 1 {
        let mut s = 0.0
        for nb in g.indices[i] {
          s += f[nb][c]
        }
        let avg = if g.k > 0 { s / g.k.to_double() } else { 0.0 }
        row[c] = alpha * avg + (1.0 - alpha) * y0[i][c]
      }
      row
    })
    f = nf
  }
  Array::makei(n, fn(i) {
    let mut best_c = 0
    for c = 1; c < n_classes; c = c + 1 {
      if f[i][c] > f[i][best_c] {
        best_c = c
      }
    }
    best_c
  })
}
