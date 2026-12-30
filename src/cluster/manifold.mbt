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
