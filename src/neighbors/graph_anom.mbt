///|
/// Shared k-nearest-neighbor graph reused across `KNNImputer`, `SMOTE`, `LOF`,
/// `SpectralClustering`, and `LabelSpreading`.
#derive(Eq, Debug)
pub(all) struct KnnGraph {
  n : Int32
  k : Int32
  indices : Array[Array[Int32]]
  distances : Array[Array[Double]]
}

///|
/// Build an exact Euclidean k-NN graph over row matrix `x` (excluding self loops).
pub fn knn_graph(
  x : @moonvec.NDArray,
  k~ : Int32,
) -> KnnGraph raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if k < 1 || n < 2 {
    raise @spec.Param("knn_graph requires k >= 1 and n >= 2")
  }
  let eff_k = if k >= n { n - 1 } else { k }
  let indices : Array[Array[Int32]] = Array(capacity=n)
  let distances : Array[Array[Double]] = Array(capacity=n)
  for i = 0; i < n; i = i + 1 {
    let pairs : Array[(Double, Int32)] = Array(capacity=n - 1)
    let bi = i * d
    for j = 0; j < n; j = j + 1 {
      if i == j {
        continue
      }
      let bj = j * d
      let mut s = 0.0
      for c = 0; c < d; c = c + 1 {
        let diff = data[bi + c] - data[bj + c]
        s += diff * diff
      }
      pairs.push((s.sqrt(), j))
    }
    pairs.sort_by(fn(a, b) {
      if a.0 < b.0 {
        -1
      } else if a.0 > b.0 {
        1
      } else {
        a.1.compare(b.1)
      }
    })
    indices.push(Array::makei(eff_k, fn(t) { pairs[t].1 }))
    distances.push(Array::makei(eff_k, fn(t) { pairs[t].0 }))
  }
  { n, k: eff_k, indices, distances, }
}

///|
/// Local Outlier Factor (LOF) unsupervised density-based anomaly scores (`> 1` indicates outlier).
pub fn local_outlier_factor(
  x : @moonvec.NDArray,
  k~ : Int32,
) -> Array[Double] raise @spec.Refused {
  let g = knn_graph(x, k~)
  let n = g.n
  let kk = g.k
  let k_dist = Array::makei(n, fn(i) {
    if kk > 0 {
      g.distances[i][kk - 1]
    } else {
      0.0
    }
  })
  let lrd = Array::make(n, 1.0)
  for i = 0; i < n; i = i + 1 {
    let mut sum_reach = 0.0
    for t = 0; t < kk; t = t + 1 {
      let nb = g.indices[i][t]
      let dist = g.distances[i][t]
      let reach = if k_dist[nb] > dist { k_dist[nb] } else { dist }
      sum_reach += reach
    }
    lrd[i] = if sum_reach > 1.0e-12 {
      kk.to_double() / sum_reach
    } else {
      1.0e6
    }
  }
  Array::makei(n, fn(i) {
    let mut acc = 0.0
    for t = 0; t < kk; t = t + 1 {
      acc += lrd[g.indices[i][t]]
    }
    if lrd[i] > 1.0e-12 {
      acc / kk.to_double() / lrd[i]
    } else {
      1.0
    }
  })
}

///|
/// Gaussian Kernel Density Estimation (KDE) returning log-density at each query point.
pub struct KernelDensity {
  bandwidth : Double
  x_train : Array[Double]
  n : Int32
  d : Int32
}

///|
/// Fit a Gaussian KDE estimator with smoothing `bandwidth`.
pub fn KernelDensity::fit(
  x : @moonvec.NDArray,
  bandwidth~ : Double = 1.0,
) -> KernelDensity raise @spec.Refused {
  if bandwidth <= 0.0 {
    raise @spec.Param("KernelDensity bandwidth must be > 0")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  { bandwidth, x_train: data, n, d, }
}

///|
/// Evaluate log-density estimates for each row in `x_query`.
pub fn KernelDensity::score_samples(
  self : KernelDensity,
  x_query : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  let (nq, dq, qdata) = @spec.to_flat_2d(x_query)
  if dq != self.d {
    raise @spec.Shape("KernelDensity feature width mismatch")
  }
  let h2 = self.bandwidth * self.bandwidth
  let log_norm = -0.5 * dq.to_double() * @math.ln(2.0 * @math.PI * h2) -
    @math.ln(self.n.to_double())
  Array::makei(nq, fn(i) {
    let mut sum_exp = 0.0
    let bi = i * dq
    for j = 0; j < self.n; j = j + 1 {
      let bj = j * self.d
      let mut d2 = 0.0
      for c = 0; c < dq; c = c + 1 {
        let diff = qdata[bi + c] - self.x_train[bj + c]
        d2 += diff * diff
      }
      sum_exp += @math.exp(-0.5 * d2 / h2)
    }
    log_norm + @math.ln(if sum_exp > 1.0e-300 { sum_exp } else { 1.0e-300 })
  })
}
