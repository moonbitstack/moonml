///|
/// Non-negative Matrix Factorization (NMF) via Lee-Seung multiplicative updates (`V ≈ W * H`).
pub fn nmf_fit_transform(
  v : @moonvec.NDArray,
  n_components~ : Int32,
  max_iter~ : Int32 = 80,
) -> (@moonvec.NDArray, @moonvec.NDArray) raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(v)
  let r = if n_components < 1 { 1 } else { n_components }
  let w = Array::makei(n * r, fn(i) { 0.5 + (i % 7).to_double() * 0.1 })
  let h = Array::makei(r * d, fn(i) { 0.5 + (i % 5).to_double() * 0.1 })
  let eps = 1.0e-12
  for _it = 0; _it < max_iter; _it = _it + 1 {
    // Update H: H <- H * (W^T V) / (W^T W H + eps)
    for k = 0; k < r; k = k + 1 {
      for j = 0; j < d; j = j + 1 {
        let mut num = 0.0
        for i = 0; i < n; i = i + 1 {
          num += w[i * r + k] * data[i * d + j]
        }
        let mut den = eps
        for i = 0; i < n; i = i + 1 {
          let mut wh = 0.0
          for q = 0; q < r; q = q + 1 {
            wh += w[i * r + q] * h[q * d + j]
          }
          den += w[i * r + k] * wh
        }
        h[k * d + j] = h[k * d + j] * (num / den)
      }
    }
    // Update W: W <- W * (V H^T) / (W H H^T + eps)
    for i = 0; i < n; i = i + 1 {
      for k = 0; k < r; k = k + 1 {
        let mut num = 0.0
        for j = 0; j < d; j = j + 1 {
          num += data[i * d + j] * h[k * d + j]
        }
        let mut den = eps
        for j = 0; j < d; j = j + 1 {
          let mut wh = 0.0
          for q = 0; q < r; q = q + 1 {
            wh += w[i * r + q] * h[q * d + j]
          }
          den += wh * h[k * d + j]
        }
        w[i * r + k] = w[i * r + k] * (num / den)
      }
    }
  }
  (@spec.from_flat_2d(n, r, w), @spec.from_flat_2d(r, d, h))
}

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
  // Normalized Laplacian L = I - D^-1/2 W D^-1/2
  let lap : Array[Array[Double]] = Array::makei(n, fn(i) {
    Array::makei(n, fn(j) {
      let base = if i == j { 1.0 } else { 0.0 }
      base - w[i][j] / (deg[i] * deg[j]).sqrt()
    })
  })
  let (evals, evecs) = @cone.jacobi_eigh(lap)
  let order = Array::makei(n, fn(i) { i })
  order.sort_by(fn(a, b) {
    if evals[a] < evals[b] {
      -1
    } else if evals[a] > evals[b] {
      1
    } else {
      0
    }
  })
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
/// Outer-totalistic 2D cellular automaton step (default rule: Conway's Game of Life `B3/S23`).
pub fn ca_step_2d(
  grid : Array[Array[Bool]],
  toroidal~ : Bool = true,
) -> Array[Array[Bool]] {
  let rows = grid.length()
  if rows == 0 {
    return []
  }
  let cols = grid[0].length()
  Array::makei(rows, fn(r) {
    Array::makei(cols, fn(c) {
      let mut neighbors = 0
      for dr = -1; dr <= 1; dr = dr + 1 {
        for dc = -1; dc <= 1; dc = dc + 1 {
          if dr == 0 && dc == 0 {
            continue
          }
          let nr = if toroidal { (r + dr + rows) % rows } else { r + dr }
          let nc = if toroidal { (c + dc + cols) % cols } else { c + dc }
          if nr >= 0 && nr < rows && nc >= 0 && nc < cols && grid[nr][nc] {
            neighbors = neighbors + 1
          }
        }
      }
      if grid[r][c] {
        neighbors == 2 || neighbors == 3
      } else {
        neighbors == 3
      }
    })
  })
}
