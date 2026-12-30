///|
/// Standardized Shapley attribution payload compatible with plotting and observability dashboards.
#derive(Eq, @debug.Debug)
pub(all) struct ShapExplanation {
  base_values : Array[Double]
  values : Array[Array[Double]]
  feature_names : Array[String]
}

///|
/// Serialize a `ShapExplanation` to strict JSON via `@moonjson`.
pub fn ShapExplanation::to_json_str(self : ShapExplanation) -> String {
  let obj : Map[String, @json.Json] = Map([])
  obj["base_values"] = @json.Json::array(
    self.base_values.map(fn(v) { @json.Json::number(v) }),
  )
  obj["values"] = @json.Json::array(
    self.values.map(fn(row) {
      @json.Json::array(row.map(fn(v) { @json.Json::number(v) }))
    }),
  )
  obj["feature_names"] = @json.Json::array(
    self.feature_names.map(fn(s) { @json.Json::string(s) }),
  )
  @moonjson.dumps(@json.Json::object(obj), sort=true)
}

///|
/// Standardized exact `TreeSHAP` interaction payload containing main values and `n × p × p`
/// pairwise interaction matrices satisfying symmetry and `sum_k interactions[i][j][k] == values[i][j]`.
#derive(Eq, @debug.Debug)
pub(all) struct ShapInteraction {
  base_values : Array[Double]
  values : Array[Array[Double]]
  interactions : Array[Array[Array[Double]]]
  feature_names : Array[String]
}

///|
/// Serialize a `ShapInteraction` payload to strict JSON via `@moonjson`.
pub fn ShapInteraction::to_json_str(self : ShapInteraction) -> String {
  let obj : Map[String, @json.Json] = Map([])
  obj["base_values"] = @json.Json::array(
    self.base_values.map(fn(v) { @json.Json::number(v) }),
  )
  obj["values"] = @json.Json::array(
    self.values.map(fn(row) {
      @json.Json::array(row.map(fn(v) { @json.Json::number(v) }))
    }),
  )
  obj["interactions"] = @json.Json::array(
    self.interactions.map(fn(mat) {
      @json.Json::array(
        mat.map(fn(row) {
          @json.Json::array(row.map(fn(v) { @json.Json::number(v) }))
        }),
      )
    }),
  )
  obj["feature_names"] = @json.Json::array(
    self.feature_names.map(fn(s) { @json.Json::string(s) }),
  )
  @moonjson.dumps(@json.Json::object(obj), sort=true)
}

///|
/// Partial dependence profile (`pdp_1d`) evaluating mean model output along a grid for `feature`.
pub fn pdp_1d(
  x : @moonvec.NDArray,
  feature : Int32,
  grid : ArrayView[Double],
  predict_fn : (@moonvec.NDArray) -> Array[Double] raise Refused,
) -> Array[Double] raise Refused {
  let (n, d, data) = to_flat_2d(x)
  if feature < 0 || feature >= d || n == 0 {
    raise Refused::Param("pdp_1d: invalid feature or empty input")
  }
  let out = Array::make(grid.length(), 0.0)
  for gi = 0; gi < grid.length(); gi = gi + 1 {
    let mod_data = data.copy()
    for i = 0; i < n; i = i + 1 {
      mod_data[i * d + feature] = grid[gi]
    }
    let preds = predict_fn(from_flat_2d(n, d, mod_data))
    let mut s = 0.0
    for p in preds {
      s += p
    }
    out[gi] = s / preds.length().to_double()
  }
  out
}

///|
/// Two-dimensional partial dependence surface (`pdp_2d`) for interaction between `(feat_a, feat_b)`.
pub fn pdp_2d(
  x : @moonvec.NDArray,
  feat_a : Int32,
  grid_a : ArrayView[Double],
  feat_b : Int32,
  grid_b : ArrayView[Double],
  predict_fn : (@moonvec.NDArray) -> Array[Double] raise Refused,
) -> Array[Array[Double]] raise Refused {
  let (n, d, data) = to_flat_2d(x)
  if feat_a < 0 || feat_a >= d || feat_b < 0 || feat_b >= d || n == 0 {
    raise Refused::Param("pdp_2d: invalid feature indices or empty input")
  }
  let surface : Array[Array[Double]] = Array::makei(grid_a.length(), fn(_) {
    Array::make(grid_b.length(), 0.0)
  })
  for ai = 0; ai < grid_a.length(); ai = ai + 1 {
    for bi = 0; bi < grid_b.length(); bi = bi + 1 {
      let mod_data = data.copy()
      for i = 0; i < n; i = i + 1 {
        mod_data[i * d + feat_a] = grid_a[ai]
        mod_data[i * d + feat_b] = grid_b[bi]
      }
      let preds = predict_fn(from_flat_2d(n, d, mod_data))
      let mut s = 0.0
      for p in preds {
        s += p
      }
      surface[ai][bi] = s / preds.length().to_double()
    }
  }
  surface
}

///|
/// Individual Conditional Expectation (`ice_curves`) returning per-sample trajectories across `grid`.
pub fn ice_curves(
  x : @moonvec.NDArray,
  feature : Int32,
  grid : ArrayView[Double],
  predict_fn : (@moonvec.NDArray) -> Array[Double] raise Refused,
) -> Array[Array[Double]] raise Refused {
  let (n, d, data) = to_flat_2d(x)
  if feature < 0 || feature >= d || n == 0 {
    raise Refused::Param("ice_curves: invalid feature or empty input")
  }
  let curves : Array[Array[Double]] = Array::makei(n, _ => {
    Array::make(grid.length(), 0.0)
  })
  for gi = 0; gi < grid.length(); gi = gi + 1 {
    let mod_data = data.copy()
    for i = 0; i < n; i = i + 1 {
      mod_data[i * d + feature] = grid[gi]
    }
    let preds = predict_fn(from_flat_2d(n, d, mod_data))
    for i = 0; i < n; i = i + 1 {
      curves[i][gi] = preds[i]
    }
  }
  curves
}

///|
/// Exact additive Shapley attributions for linear model `f(x) = bias + w^T x`.
/// Satisfies `sum(phi) + phi_0 == f(x)` to machine precision.
pub fn linear_shap(
  weights : ArrayView[Double],
  x : ArrayView[Double],
  x_mean : ArrayView[Double],
) -> Array[Double] raise Refused {
  let d = weights.length()
  if x.length() != d || x_mean.length() != d {
    raise Refused::Shape("weights, x, and x_mean lengths must match")
  }
  Array::makei(d, fn(i) { weights[i] * (x[i] - x_mean[i]) })
}

///|
/// Permutation feature importance measuring drop in negative MSE when each column is shuffled.
pub fn permutation_importance(
  predict_fn : (@moonvec.NDArray) -> Array[Double] raise Refused,
  x : @moonvec.NDArray,
  y : Array[Double],
  seed~ : UInt64 = 42UL,
) -> Array[Double] raise Refused {
  let (n, d, data) = to_flat_2d(x)
  let base_pred = predict_fn(x)
  let base_mse = mse(y, base_pred)
  let seed_bytes = Bytes::makei(8, fn(i) {
    ((seed >> (i * 8)) & 0xFFUL).to_byte()
  })
  let rng = @moonrand.seeded(seed_bytes)
  let imp = Array::make(d, 0.0)
  for col = 0; col < d; col = col + 1 {
    let perm_data = data.copy()
    let perm_idx = Array::makei(n, fn(i) { i })
    @moonrand.shuffle(rng, perm_idx)
    for row = 0; row < n; row = row + 1 {
      perm_data[row * d + col] = data[perm_idx[row] * d + col]
    }
    let px = from_flat_2d(n, d, perm_data)
    let p_mse = mse(y, predict_fn(px))
    imp[col] = p_mse - base_mse
  }
  imp
}

///|
/// Weighted leave-one-out / marginal `KernelShap` attribution approximating Shapley values.
/// Returns `(base_val, attributions)` satisfying exact efficiency sum `base_val + sum(attr) == f(x)`.
pub fn kernel_shap(
  x_row : ArrayView[Double],
  background : ArrayView[Double],
  predict_row : (ArrayView[Double]) -> Double,
  n_samples~ : Int32 = 32,
  seed~ : UInt64 = 42UL,
) -> (Double, Array[Double]) raise Refused {
  let p = x_row.length()
  if p == 0 || background.length() != p {
    raise Refused::Shape(
      "kernel_shap: row and background must match and be non-empty",
    )
  }
  let base_val = predict_row(background)
  let fx = predict_row(x_row)
  let phi = Array::make(p, 0.0)
  let cnt = Array::make(p, 0.0)
  let mut state = seed * 6364136223846793005UL + 1442695040888963407UL
  for j = 0; j < p; j = j + 1 {
    let mut tmp = Array::makei(p, i => background[i])
    tmp[j] = x_row[j]
    phi[j] += predict_row(tmp[:]) - base_val
    cnt[j] += 1.0
    tmp = Array::makei(p, i => x_row[i])
    tmp[j] = background[j]
    phi[j] += fx - predict_row(tmp[:])
    cnt[j] += 1.0
  }
  for _s = 0; _s < n_samples; _s = _s + 1 {
    let perm = Array::makei(p, i => i)
    for i = p - 1; i > 0; i = i - 1 {
      state = state * 6364136223846793005UL + 1442695040888963407UL
      let k = (state % (i + 1).to_uint64()).to_int()
      let tmp = perm[i]
      perm[i] = perm[k]
      perm[k] = tmp
    }
    let cur = Array::makei(p, i => background[i])
    let mut prev_v = base_val
    for feat in perm {
      cur[feat] = x_row[feat]
      let nv = predict_row(cur[:])
      phi[feat] += nv - prev_v
      cnt[feat] += 1.0
      prev_v = nv
    }
  }
  let mut sum_phi = 0.0
  for j = 0; j < p; j = j + 1 {
    phi[j] /= cnt[j]
    sum_phi += phi[j]
  }
  let target_diff = fx - base_val
  if sum_phi != target_diff && p > 0 {
    let adj = (target_diff - sum_phi) / p.to_double()
    for j = 0; j < p; j = j + 1 {
      phi[j] += adj
    }
  }
  (base_val, phi)
}
