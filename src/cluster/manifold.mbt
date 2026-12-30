///|
/// Spectral clustering using `@neighbors.knn_graph` affinity and `@moonopt/cone.jacobi_eigh`.
pub fn spectral_clustering(
  x : @moonvec.NDArray,
  n_clusters~ : Int32,
  k~ : Int32 = 4,
) -> Array[Int32] raise @spec.Refused {
  let g = @neighbors.knn_graph(x, k~)
  let n = g.n
  let w : Array[Array[Double]] = Array::makei(n, fn(_i) { Array::make(n, 0.0) })
  for i = 0; i < n; i = i + 1 {
    for t = 0; t < g.k; t = t + 1 {
      let j = g.indices[i][t]
      let d2 = g.distances[i][t] * g.distances[i][t]
      let a = @math.exp(-d2)
      w[i][j] = a
      w[j][i] = a
    }
  }
  let deg = Array::makei(n, fn(i) {
    let mut s = 0.0
    for j = 0; j < n; j = j + 1 {
      s += w[i][j]
    }
    if s > 1.0e-12 {
      s
    } else {
      1.0
    }
  })
  let lap : Array[Array[Double]] = Array::makei(n, fn(i) {
    Array::makei(n, fn(j) {
      let base = if i == j { 1.0 } else { 0.0 }
      base - w[i][j] / (deg[i] * deg[j]).sqrt()
    })
  })
  let (evals, evecs) = @cone.jacobi_eigh(lap)
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(a, b) { evals[a].compare(evals[b]) })
  let nc = if n_clusters < 1 {
    1
  } else if n_clusters > n {
    n
  } else {
    n_clusters
  }
  let emb_data : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    for c = 0; c < nc; c = c + 1 {
      emb_data.push(evecs[i][order[c]])
    }
  }
  let emb = @spec.from_flat_2d(n, nc, emb_data)
  let km = KMeans::new(k=nc).fit(emb)
  km.predict(emb)
}

///|
/// Isomap nonlinear manifold embedding: constructs the symmetric k-NN graph via `@neighbors.knn_graph`,
/// computes all-pairs shortest geodesic distances (Floyd-Warshall), and projects via classical MDS.
pub fn isomap(
  x : @moonvec.NDArray,
  n_components~ : Int32 = 2,
  k~ : Int32 = 5,
) -> @moonvec.NDArray raise @spec.Refused {
  let g = @neighbors.knn_graph(x, k~)
  let n = g.n
  let inf = 1.0e30
  let dist = Array::makei(n, fn(i) {
    Array::makei(n, fn(j) { if i == j { 0.0 } else { inf } })
  })
  for i = 0; i < n; i = i + 1 {
    for t = 0; t < g.k; t = t + 1 {
      let j = g.indices[i][t]
      let d = g.distances[i][t]
      if d < dist[i][j] {
        dist[i][j] = d
        dist[j][i] = d
      }
    }
  }
  for m = 0; m < n; m = m + 1 {
    for i = 0; i < n; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        let cand = dist[i][m] + dist[m][j]
        if cand < dist[i][j] {
          dist[i][j] = cand
        }
      }
    }
  }
  // Replace unreachable distances with finite max observed distance
  let mut max_d = 1.0
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      if dist[i][j] < inf * 0.5 && dist[i][j] > max_d {
        max_d = dist[i][j]
      }
    }
  }
  let d2 = Array::makei(n, fn(i) {
    Array::makei(n, fn(j) {
      let v = if dist[i][j] < inf * 0.5 { dist[i][j] } else { max_d * 1.5 }
      v * v
    })
  })
  // Double-center Gram matrix B = -0.5 * H * D^2 * H
  let row_mean = Array::make(n, 0.0)
  let mut grand_mean = 0.0
  for i = 0; i < n; i = i + 1 {
    let mut s = 0.0
    for j = 0; j < n; j = j + 1 {
      s += d2[i][j]
    }
    row_mean[i] = s / n.to_double()
    grand_mean += row_mean[i]
  }
  grand_mean /= n.to_double()
  let bmat = Array::makei(n, fn(i) {
    Array::makei(n, fn(j) {
      -0.5 * (d2[i][j] - row_mean[i] - row_mean[j] + grand_mean)
    })
  })
  let (evals, evecs) = @cone.jacobi_eigh(bmat)
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(a, b) { evals[b].compare(evals[a]) })
  let nc = if n_components < 1 {
    1
  } else if n_components > n {
    n
  } else {
    n_components
  }
  let out = Array::make(n * nc, 0.0)
  for c = 0; c < nc; c = c + 1 {
    let lam = evals[order[c]].max(0.0).sqrt()
    for i = 0; i < n; i = i + 1 {
      out[i * nc + c] = evecs[i][order[c]] * lam
    }
  }
  @spec.from_flat_2d(n, nc, out)
}

///|
/// Locally Linear Embedding (`LLE`) preserving local neighborhood reconstruction weights
/// via `@neighbors.knn_graph` and `@moonopt/cone.jacobi_eigh`.
pub fn lle(
  x : @moonvec.NDArray,
  n_components~ : Int32 = 2,
  k~ : Int32 = 5,
  reg~ : Double = 1.0e-3,
) -> @moonvec.NDArray raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let g = @neighbors.knn_graph(x, k~)
  let kk = g.k
  let w = Array::makei(n, fn(_) { Array::make(n, 0.0) })
  for i = 0; i < n; i = i + 1 {
    let nbrs = g.indices[i]
    // Local covariance matrix C_ab = (x_a - x_i) . (x_b - x_i)
    let cov = Array::makei(kk, fn(a) {
      let ia = nbrs[a]
      Array::makei(kk, fn(b) {
        let ib = nbrs[b]
        let mut s = 0.0
        for j = 0; j < d; j = j + 1 {
          s += (data[ia * d + j] - data[i * d + j]) *
            (data[ib * d + j] - data[i * d + j])
        }
        s
      })
    })
    let mut trace = 0.0
    for a = 0; a < kk; a = a + 1 {
      trace += cov[a][a]
    }
    let eps = (reg * trace).max(1.0e-6)
    for a = 0; a < kk; a = a + 1 {
      cov[a][a] += eps
    }
    let c_flat = Array::make(kk * kk, 0.0)
    for a = 0; a < kk; a = a + 1 {
      for b = 0; b < kk; b = b + 1 {
        c_flat[a * kk + b] = cov[a][b]
      }
    }
    let ones = @moonvec.array(Array::make(kk, 1.0)) catch {
      _ => raise @spec.Convergence("lle: vector alloc failed")
    }
    let sol = @linalg.solve(@spec.from_flat_2d(kk, kk, c_flat), ones) catch {
      _ => ones
    }
    let ws = sol.to_doubles() catch { _ => Array::make(kk, 1.0) }
    let mut sum_w = 0.0
    for a = 0; a < kk; a = a + 1 {
      sum_w += ws[a]
    }
    let denom = if sum_w.abs() > 1.0e-12 { sum_w } else { 1.0 }
    for a = 0; a < kk; a = a + 1 {
      w[i][nbrs[a]] = ws[a] / denom
    }
  }
  // Build M = (I - W)^T (I - W)
  let m_mat = Array::makei(n, fn(a) {
    Array::makei(n, fn(b) {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        let ia = (if i == a { 1.0 } else { 0.0 }) - w[i][a]
        let ib = (if i == b { 1.0 } else { 0.0 }) - w[i][b]
        s += ia * ib
      }
      s
    })
  })
  let (evals, evecs) = @cone.jacobi_eigh(m_mat)
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(a, b) { evals[a].compare(evals[b]) })
  let nc = n_components.max(1).min((n - 1).max(1))
  let out = Array::make(n * nc, 0.0)
  for c = 0; c < nc; c = c + 1 {
    let col = if c + 1 < order.length() { order[c + 1] } else { order[c] }
    for i = 0; i < n; i = i + 1 {
      out[i * nc + c] = evecs[i][col]
    }
  }
  @spec.from_flat_2d(n, nc, out)
}

///|
/// t-SNE nonlinear manifold projection with binary-searched perplexity calibration,
/// early exaggeration, and momentum gradient descent.
pub fn tsne(
  x : @moonvec.NDArray,
  n_components~ : Int32 = 2,
  perplexity~ : Double = 10.0,
  learning_rate~ : Double = 20.0,
  n_iter~ : Int32 = 200,
  seed~ : UInt64 = 42UL,
) -> @moonvec.NDArray raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n < 3 {
    raise @spec.Refused::Shape("tsne requires at least 3 samples")
  }
  let target_h = @math.ln(perplexity.max(2.0).min((n - 1).to_double()))
  // Pairwise squared Euclidean distances
  let dist2 = Array::makei(n, fn(i) {
    Array::makei(n, fn(j) {
      let mut s = 0.0
      for f = 0; f < d; f = f + 1 {
        let diff = data[i * d + f] - data[j * d + f]
        s += diff * diff
      }
      s
    })
  })
  // Conditional probabilities P_{j|i} via binary search over precision beta
  let p_cond = Array::makei(n, fn(_) { Array::make(n, 0.0) })
  for i = 0; i < n; i = i + 1 {
    let mut lo = 1.0e-4
    let mut hi = 1.0e4
    let mut beta = 1.0
    for _step = 0; _step < 30; _step = _step + 1 {
      let mut sum_p = 0.0
      for j = 0; j < n; j = j + 1 {
        if j != i {
          let v = @math.exp(-dist2[i][j] * beta)
          p_cond[i][j] = v
          sum_p += v
        }
      }
      if sum_p <= 1.0e-18 {
        hi = beta
        beta = 0.5 * (lo + hi)
        continue
      }
      let mut h = 0.0
      for j = 0; j < n; j = j + 1 {
        if j != i {
          let pj = p_cond[i][j] / sum_p
          p_cond[i][j] = pj
          if pj > 1.0e-18 {
            h -= pj * @math.ln(pj)
          }
        }
      }
      let diff = h - target_h
      if diff.abs() < 1.0e-3 {
        break
      }
      if diff > 0.0 {
        lo = beta
        beta = 0.5 * (lo + hi)
      } else {
        hi = beta
        beta = 0.5 * (lo + hi)
      }
    }
  }
  let nf = n.to_double()
  let p_sym = Array::makei(n, fn(i) {
    Array::makei(n, fn(j) {
      if i == j {
        0.0
      } else {
        ((p_cond[i][j] + p_cond[j][i]) / (2.0 * nf)).max(1.0e-12)
      }
    })
  })
  // Deterministic small initialization
  let nc = n_components.max(1)
  let mut state = seed * 6364136223846793005UL + 1442695040888963407UL
  let y = Array::makei(n, fn(_) {
    Array::makei(nc, fn(_) {
      state = state * 6364136223846793005UL + 1442695040888963407UL
      let u = (state >> 11).to_double() / 9007199254740992.0
      (u - 0.5) * 0.02
    })
  })
  let vel = Array::makei(n, fn(_) { Array::make(nc, 0.0) })
  let exag_end = n_iter / 4
  for it = 0; it < n_iter; it = it + 1 {
    let exag = if it < exag_end { 4.0 } else { 1.0 }
    let mom = if it < exag_end { 0.5 } else { 0.8 }
    let num = Array::makei(n, fn(_) { Array::make(n, 0.0) })
    let mut sum_q = 0.0
    for i = 0; i < n; i = i + 1 {
      for j = i + 1; j < n; j = j + 1 {
        let mut d2 = 0.0
        for c = 0; c < nc; c = c + 1 {
          let df = y[i][c] - y[j][c]
          d2 += df * df
        }
        let inv = 1.0 / (1.0 + d2)
        num[i][j] = inv
        num[j][i] = inv
        sum_q += 2.0 * inv
      }
    }
    let sq = sum_q.max(1.0e-18)
    let grad = Array::makei(n, fn(_) { Array::make(nc, 0.0) })
    for i = 0; i < n; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        if i == j {
          continue
        }
        let qij = (num[i][j] / sq).max(1.0e-12)
        let mult = 4.0 * (exag * p_sym[i][j] - qij) * num[i][j]
        for c = 0; c < nc; c = c + 1 {
          grad[i][c] += mult * (y[i][c] - y[j][c])
        }
      }
    }
    for i = 0; i < n; i = i + 1 {
      for c = 0; c < nc; c = c + 1 {
        vel[i][c] = mom * vel[i][c] - learning_rate * grad[i][c]
        y[i][c] += vel[i][c]
      }
    }
    // Re-center embedding for numerical stability
    for c = 0; c < nc; c = c + 1 {
      let mut m = 0.0
      for i = 0; i < n; i = i + 1 {
        m += y[i][c]
      }
      m /= nf
      for i = 0; i < n; i = i + 1 {
        y[i][c] -= m
      }
    }
  }
  let out = Array::make(n * nc, 0.0)
  for i = 0; i < n; i = i + 1 {
    for c = 0; c < nc; c = c + 1 {
      out[i * nc + c] = y[i][c]
    }
  }
  @spec.from_flat_2d(n, nc, out)
}
