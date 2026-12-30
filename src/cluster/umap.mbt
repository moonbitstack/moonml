///|
/// Uniform Manifold Approximation and Projection (`UMAP`) with fuzzy simplicial set graph
/// construction over `@neighbors.knn_graph`, negative-sampling cross-entropy SGD optimization,
/// and out-of-sample `transform` induction.
pub struct Umap {
  n_components : Int32
  n_neighbors : Int32
  min_dist : Double
  n_epochs : Int32
  learning_rate : Double
  seed : UInt64
  x_train : Array[Double]
  emb_train : Array[Double]
  n_train : Int32
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates an unfitted `Umap` manifold projector.
pub fn Umap::new(
  n_components~ : Int32 = 2,
  n_neighbors~ : Int32 = 6,
  min_dist~ : Double = 0.1,
  n_epochs~ : Int32 = 120,
  learning_rate~ : Double = 1.0,
  seed~ : UInt64 = 42UL,
) -> Umap raise @spec.Refused {
  if n_components < 1 || n_neighbors < 2 || n_epochs < 1 {
    raise @spec.Refused::Param("Umap: invalid hyperparameters")
  }
  {
    n_components,
    n_neighbors,
    min_dist: min_dist.max(1.0e-3),
    n_epochs,
    learning_rate,
    seed,
    x_train: [],
    emb_train: [],
    n_train: 0,
    in_dim: 0,
    fitted: false,
  }
}

///|
fn umap_fit_sigma(dists : Array[Double], target : Double) -> Double {
  let mut lo = 1.0e-5
  let mut hi = 1.0e4
  let mut mid = 1.0
  for _it = 0; _it < 32; _it = _it + 1 {
    let mut s = 0.0
    for d in dists {
      s += @math.exp(-d / mid)
    }
    if (s - target).abs() < 1.0e-4 {
      break
    }
    if s > target {
      hi = mid
      mid = 0.5 * (lo + hi)
    } else {
      lo = mid
      mid = 0.5 * (lo + hi)
    }
  }
  mid
}

///|
fn umap_fit_ab(min_dist : Double) -> (Double, Double) {
  let md = min_dist.max(1.0e-3).min(2.0)
  // Smooth curve approximation for standard spread = 1.0
  let a = (1.929 - 0.85 * md).max(0.4)
  let b = (0.7915 + 0.18 * md).max(0.5)
  (a, b)
}

///|
pub impl @spec.Transformer for Umap with fn fit(self, x) {
  let (n, d, data) = @spec.to_flat_2d(x)
  let kk = self.n_neighbors.min((n - 1).max(1))
  let g = @neighbors.knn_graph(x, k=kk)
  let target = @math.log2(kk.to_double().max(2.0))
  // Directed fuzzy simplicial set weights p_{j|i}
  let p_dir = Array::makei(n, fn(_) { Array::make(n, 0.0) })
  for i = 0; i < n; i = i + 1 {
    let ds = g.distances[i]
    let rho = if ds.is_empty() { 0.0 } else { ds[0] }
    let shifted = ds.map(fn(v) { (v - rho).max(0.0) })
    let sigma = umap_fit_sigma(shifted, target)
    for t = 0; t < g.k; t = t + 1 {
      let j = g.indices[i][t]
      p_dir[i][j] = @math.exp(-shifted[t] / sigma.max(1.0e-9))
    }
  }
  // Fuzzy union symmetrization: p_ij = p_{i|j} + p_{j|i} - p_{i|j} * p_{j|i}
  let edges : Array[(Int32, Int32, Double)] = []
  for i = 0; i < n; i = i + 1 {
    for j = i + 1; j < n; j = j + 1 {
      let w = p_dir[i][j] + p_dir[j][i] - p_dir[i][j] * p_dir[j][i]
      if w > 1.0e-4 {
        edges.push((i, j, w))
      }
    }
  }
  let nc = self.n_components
  let (a_param, b_param) = umap_fit_ab(self.min_dist)
  let mut state = self.seed * 6364136223846793005UL + 1442695040888963407UL
  let emb = Array::makei(n, fn(_) {
    Array::makei(nc, fn(_) {
      state = state * 6364136223846793005UL + 1442695040888963407UL
      let u = (state >> 11).to_double() / 9007199254740992.0
      (u - 0.5) * 4.0
    })
  })
  // Negative-sampling cross-entropy SGD
  for ep = 0; ep < self.n_epochs; ep = ep + 1 {
    let alpha = self.learning_rate *
      (1.0 - ep.to_double() / self.n_epochs.to_double())
    for edge in edges {
      let (u, v, w) = edge
      let mut d2 = 0.0
      for c = 0; c < nc; c = c + 1 {
        let df = emb[u][c] - emb[v][c]
        d2 += df * df
      }
      if d2 > 1.0e-10 {
        let pow_b = @math.pow(d2, b_param)
        let grad_coeff = -2.0 *
          a_param *
          b_param *
          @math.pow(d2, b_param - 1.0) /
          (1.0 + a_param * pow_b)
        for c = 0; c < nc; c = c + 1 {
          let g_step = (grad_coeff * (emb[u][c] - emb[v][c]) * w)
            .max(-4.0)
            .min(4.0)
          emb[u][c] += alpha * g_step
          emb[v][c] -= alpha * g_step
        }
      }
      // 3 negative samples per positive edge
      for _ns = 0; _ns < 3; _ns = _ns + 1 {
        state = state * 6364136223846793005UL + 1442695040888963407UL
        let neg = (state % n.to_uint64()).to_int()
        if neg == u {
          continue
        }
        let mut nd2 = 0.0
        for c = 0; c < nc; c = c + 1 {
          let df = emb[u][c] - emb[neg][c]
          nd2 += df * df
        }
        let rep = 2.0 *
          b_param /
          (
            (0.001 + nd2) *
            (1.0 + a_param * @math.pow(nd2.max(1.0e-6), b_param))
          )
        for c = 0; c < nc; c = c + 1 {
          let g_step = (rep * (emb[u][c] - emb[neg][c])).max(-4.0).min(4.0)
          emb[u][c] += alpha * g_step
        }
      }
    }
  }
  let emb_flat = Array::make(n * nc, 0.0)
  for i = 0; i < n; i = i + 1 {
    for c = 0; c < nc; c = c + 1 {
      emb_flat[i * nc + c] = emb[i][c]
    }
  }
  {
    n_components: self.n_components,
    n_neighbors: self.n_neighbors,
    min_dist: self.min_dist,
    n_epochs: self.n_epochs,
    learning_rate: self.learning_rate,
    seed: self.seed,
    x_train: data,
    emb_train: emb_flat,
    n_train: n,
    in_dim: d,
    fitted: true,
  }
}

///|
pub impl @spec.Transformer for Umap with fn transform(self, x) {
  if !self.fitted {
    raise @spec.NotFitted("Umap is not fitted")
  }
  let (m, d, data) = @spec.to_flat_2d(x)
  if d != self.in_dim {
    raise @spec.Shape("Umap::transform: feature dimension mismatch")
  }
  let nc = self.n_components
  let kk = self.n_neighbors.min(self.n_train)
  let out = Array::make(m * nc, 0.0)
  for i = 0; i < m; i = i + 1 {
    // Inverse-distance weighted induction over k nearest training neighbors
    let dists : Array[(Double, Int32)] = []
    for j = 0; j < self.n_train; j = j + 1 {
      let mut s = 0.0
      for f = 0; f < d; f = f + 1 {
        let df = data[i * d + f] - self.x_train[j * d + f]
        s += df * df
      }
      dists.push((s.sqrt(), j))
    }
    dists.sort_by(fn(a, b) { a.0.compare(b.0) })
    let mut wsum = 0.0
    for t = 0; t < kk; t = t + 1 {
      let (dist, j) = dists[t]
      let w = 1.0 / (dist + 1.0e-6)
      wsum += w
      for c = 0; c < nc; c = c + 1 {
        out[i * nc + c] += w * self.emb_train[j * nc + c]
      }
    }
    for c = 0; c < nc; c = c + 1 {
      out[i * nc + c] /= wsum.max(1.0e-12)
    }
  }
  @spec.from_flat_2d(m, nc, out)
}

///|
/// Convenience method returning the fitted low-dimensional embedding of `x`.
pub fn Umap::fit_transform(
  self : Umap,
  x : @moonvec.NDArray,
) -> (Umap, @moonvec.NDArray) raise @spec.Refused {
  let fitted = @spec.Transformer::fit(self, x)
  let emb = @spec.from_flat_2d(
    fitted.n_train,
    fitted.n_components,
    fitted.emb_train,
  )
  (fitted, emb)
}
