///|
/// Maps projected rows back into the original feature space.
pub fn PCA::inverse_transform(
  self : PCA,
  z : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("PCA is not fitted")
  }
  let (n_rows, k, data) = @spec.to_flat_2d(z)
  if k != self.n_components {
    raise @spec.Refused::Shape("PCA::inverse_transform: component mismatch")
  }
  let p = self.mean.length()
  let out = Array::make(n_rows * p, 0.0)
  for i = 0; i < n_rows; i = i + 1 {
    for j = 0; j < p; j = j + 1 {
      let mut s = self.mean[j]
      for c = 0; c < k; c = c + 1 {
        s += data[i * k + c] * self.components[c][j]
      }
      out[i * p + j] = s
    }
  }
  @spec.from_flat_2d(n_rows, p, out)
}

///|
/// Diagonal-covariance Gaussian Mixture Model trained via Expectation-Maximization.
pub struct GMM {
  n_components : Int32
  max_iter : Int32
  tol : Double
  reg_covar : Double
  weights : Array[Double]
  means : Array[Array[Double]]
  vars : Array[Array[Double]]
  in_dim : Int32
  log_likelihood : Double
  n_samples_fitted : Int32
  fitted : Bool
}

///|
/// Creates an unfitted Gaussian mixture model with `n_components`, `max_iter`, `tol` and covariance regularisation `reg_covar`.
pub fn GMM::new(
  n_components~ : Int32 = 2,
  max_iter~ : Int32 = 100,
  tol~ : Double = 1.0e-4,
  reg_covar~ : Double = 1.0e-6,
) -> GMM raise @spec.Refused {
  if n_components <= 0 || max_iter <= 0 || tol <= 0.0 || reg_covar <= 0.0 {
    raise @spec.Refused::Param("GMM: invalid parameters")
  }
  {
    n_components,
    max_iter,
    tol,
    reg_covar,
    weights: [],
    means: [],
    vars: [],
    in_dim: 0,
    log_likelihood: 0.0,
    n_samples_fitted: 0,
    fitted: false,
  }
}

///|
fn log_gauss_diag(
  data : Array[Double],
  off : Int32,
  mean : Array[Double],
  variance : Array[Double],
  d : Int32,
) -> Double {
  let mut s = 0.0
  for j = 0; j < d; j = j + 1 {
    let v = variance[j]
    let df = data[off + j] - mean[j]
    s += @math.ln(2.0 * @math.PI * v) + df * df / v
  }
  -0.5 * s
}

///|
pub fn GMM::fit(self : GMM, x : @moonvec.NDArray) -> GMM raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let k = self.n_components
  if n < k {
    raise @spec.Refused::Shape("GMM::fit: rows < n_components")
  }
  let km = KMeans::new(k~, seed=42).fit(x)
  let weights = Array::make(k, 1.0 / k.to_double())
  let means = Array::makei(k, c => km.centroids[c].copy())
  let vars = Array::makei(k, _ => Array::make(d, 1.0))
  for j = 0; j < d; j = j + 1 {
    let mut m = 0.0
    for i = 0; i < n; i = i + 1 {
      m += data[i * d + j]
    }
    m /= n.to_double()
    let mut v = 0.0
    for i = 0; i < n; i = i + 1 {
      let df = data[i * d + j] - m
      v += df * df
    }
    let gv = v / n.to_double() + self.reg_covar
    for c = 0; c < k; c = c + 1 {
      vars[c][j] = gv
    }
  }
  let mut prev_ll = -1.0e300
  let mut cur_ll = 0.0
  let resp = Array::make(n * k, 0.0)
  for _it = 0; _it < self.max_iter; _it = _it + 1 {
    // E-step
    cur_ll = 0.0
    for i = 0; i < n; i = i + 1 {
      let lp = Array::make(k, 0.0)
      let mut max_lp = -1.0e300
      for c = 0; c < k; c = c + 1 {
        let v = @math.ln(weights[c].max(1.0e-15)) +
          log_gauss_diag(data, i * d, means[c], vars[c], d)
        lp[c] = v
        if v > max_lp {
          max_lp = v
        }
      }
      let mut sum_e = 0.0
      for c = 0; c < k; c = c + 1 {
        let e = @math.exp(lp[c] - max_lp)
        resp[i * k + c] = e
        sum_e += e
      }
      cur_ll += max_lp + @math.ln(sum_e)
      for c = 0; c < k; c = c + 1 {
        resp[i * k + c] /= sum_e
      }
    }
    // M-step
    for c = 0; c < k; c = c + 1 {
      let mut nk = 0.0
      for i = 0; i < n; i = i + 1 {
        nk += resp[i * k + c]
      }
      let nk_safe = nk.max(1.0e-12)
      weights[c] = nk_safe / n.to_double()
      for j = 0; j < d; j = j + 1 {
        let mut ms = 0.0
        for i = 0; i < n; i = i + 1 {
          ms += resp[i * k + c] * data[i * d + j]
        }
        let mc = ms / nk_safe
        means[c][j] = mc
        let mut vs = 0.0
        for i = 0; i < n; i = i + 1 {
          let df = data[i * d + j] - mc
          vs += resp[i * k + c] * df * df
        }
        vars[c][j] = vs / nk_safe + self.reg_covar
      }
    }
    if (cur_ll - prev_ll).abs() < self.tol {
      break
    }
    prev_ll = cur_ll
  }
  {
    n_components: k,
    max_iter: self.max_iter,
    tol: self.tol,
    reg_covar: self.reg_covar,
    weights,
    means,
    vars,
    in_dim: d,
    log_likelihood: cur_ll,
    n_samples_fitted: n,
    fitted: true,
  }
}

///|
pub fn GMM::predict_proba(
  self : GMM,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("GMM is not fitted")
  }
  let (n, d, data) = @spec.to_flat_2d(x)
  if d != self.in_dim {
    raise @spec.Refused::Shape("GMM: feature dimension mismatch")
  }
  let k = self.n_components
  let out = Array::make(n * k, 0.0)
  for i = 0; i < n; i = i + 1 {
    let lp = Array::make(k, 0.0)
    let mut max_lp = -1.0e300
    for c = 0; c < k; c = c + 1 {
      let v = @math.ln(self.weights[c].max(1.0e-15)) +
        log_gauss_diag(data, i * d, self.means[c], self.vars[c], d)
      lp[c] = v
      if v > max_lp {
        max_lp = v
      }
    }
    let mut s = 0.0
    for c = 0; c < k; c = c + 1 {
      let e = @math.exp(lp[c] - max_lp)
      out[i * k + c] = e
      s += e
    }
    for c = 0; c < k; c = c + 1 {
      out[i * k + c] /= s
    }
  }
  @spec.from_flat_2d(n, k, out)
}

///|
pub fn GMM::predict(
  self : GMM,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  let (n, k, pdata) = @spec.to_flat_2d(self.predict_proba(x))
  let out = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let mut best_c = 0
    let mut best_p = pdata[i * k]
    for c = 1; c < k; c = c + 1 {
      if pdata[i * k + c] > best_p {
        best_p = pdata[i * k + c]
        best_c = c
      }
    }
    out[i] = best_c
  }
  out
}

///|
/// Returns the number of free parameters in the Gaussian mixture.
pub fn GMM::n_params(self : GMM) -> Int32 {
  let k = self.n_components
  let d = self.in_dim
  2 * k * d + (k - 1)
}

///|
/// Returns the Bayesian information criterion of the fitted Gaussian mixture.
pub fn GMM::bic(self : GMM) -> Double {
  -2.0 * self.log_likelihood +
  self.n_params().to_double() * @math.ln(self.n_samples_fitted.to_double())
}

///|
/// Returns the Akaike information criterion of the fitted Gaussian mixture.
pub fn GMM::aic(self : GMM) -> Double {
  -2.0 * self.log_likelihood + 2.0 * self.n_params().to_double()
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum Linkage {
  /// Linkage criterion for agglomerative clustering.
  Single
  Complete
  Average
  Ward
}

///|
/// Bottom-up Agglomerative Hierarchical Clustering.
pub struct AgglomerativeClustering {
  n_clusters : Int32
  linkage : Linkage
}

///|
/// Creates an agglomerative clustering model with `n_clusters` clusters and `linkage` criterion.
pub fn AgglomerativeClustering::new(
  n_clusters~ : Int32 = 2,
  linkage~ : Linkage = Linkage::Average,
) -> AgglomerativeClustering raise @spec.Refused {
  if n_clusters <= 0 {
    raise @spec.Refused::Param(
      "AgglomerativeClustering: n_clusters must be > 0",
    )
  }
  { n_clusters, linkage, }
}

///|
fn cluster_dist(
  a : Array[Int32],
  b : Array[Int32],
  data : Array[Double],
  d : Int32,
  link : Linkage,
) -> Double {
  match link {
    Single => {
      let mut best = 1.0e300
      for i in a {
        let ri = row_slice(data, d, i)
        for j in b {
          let dist = sq_dist(ri, row_slice(data, d, j)).sqrt()
          if dist < best {
            best = dist
          }
        }
      }
      best
    }
    Complete => {
      let mut best = -1.0
      for i in a {
        let ri = row_slice(data, d, i)
        for j in b {
          let dist = sq_dist(ri, row_slice(data, d, j)).sqrt()
          if dist > best {
            best = dist
          }
        }
      }
      best
    }
    Average => {
      let mut sum = 0.0
      for i in a {
        let ri = row_slice(data, d, i)
        for j in b {
          sum += sq_dist(ri, row_slice(data, d, j)).sqrt()
        }
      }
      sum / (a.length() * b.length()).to_double()
    }
    Ward => {
      let na = a.length().to_double()
      let nb = b.length().to_double()
      let ma = Array::make(d, 0.0)
      let mb = Array::make(d, 0.0)
      for i in a {
        for j = 0; j < d; j = j + 1 {
          ma[j] += data[i * d + j] / na
        }
      }
      for i in b {
        for j = 0; j < d; j = j + 1 {
          mb[j] += data[i * d + j] / nb
        }
      }
      (na * nb / (na + nb) * sq_dist(ma, mb)).sqrt()
    }
  }
}

///|
/// Fits the linkage tree on `x` and returns a cluster label for each row.
pub fn AgglomerativeClustering::fit_predict(
  self : AgglomerativeClustering,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n < self.n_clusters {
    raise @spec.Refused::Shape("rows < n_clusters")
  }
  let clusters : Array[Array[Int32]] = Array::makei(n, i => [i])
  while clusters.length() > self.n_clusters {
    let mut best_a = 0
    let mut best_b = 1
    let mut best_d = 1.0e300
    for i = 0; i < clusters.length(); i = i + 1 {
      for j = i + 1; j < clusters.length(); j = j + 1 {
        let dist = cluster_dist(clusters[i], clusters[j], data, d, self.linkage)
        if dist < best_d {
          best_d = dist
          best_a = i
          best_b = j
        }
      }
    }
    for idx in clusters[best_b] {
      clusters[best_a].push(idx)
    }
    let _ = clusters.remove(best_b)
  }
  let labels = Array::make(n, 0)
  for cid = 0; cid < clusters.length(); cid = cid + 1 {
    for idx in clusters[cid] {
      labels[idx] = cid
    }
  }
  labels
}

///|
/// Mean silhouette coefficient in `[-1, 1]` evaluating cluster cohesion and separation.
pub fn silhouette_score(
  x : @moonvec.NDArray,
  labels : Array[Int32],
) -> Double raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n != labels.length() || n < 2 {
    raise @spec.Refused::Shape("silhouette_score: invalid inputs")
  }
  let mut total = 0.0
  for i = 0; i < n; i = i + 1 {
    let ci = labels[i]
    let ri = row_slice(data, d, i)
    let mut intra_sum = 0.0
    let mut intra_cnt = 0
    let inter_sum : Map[Int32, Double] = Map([])
    let inter_cnt : Map[Int32, Int32] = Map([])
    for j = 0; j < n; j = j + 1 {
      if i == j {
        continue
      }
      let dist = sq_dist(ri, row_slice(data, d, j)).sqrt()
      let cj = labels[j]
      if cj == ci {
        intra_sum += dist
        intra_cnt += 1
      } else {
        inter_sum[cj] = inter_sum.get(cj).unwrap_or(0.0) + dist
        inter_cnt[cj] = inter_cnt.get(cj).unwrap_or(0) + 1
      }
    }
    if intra_cnt == 0 || inter_sum.is_empty() {
      continue
    }
    let a = intra_sum / intra_cnt.to_double()
    let mut b = 1.0e300
    for c, s in inter_sum {
      let avg = s / inter_cnt[c].to_double()
      if avg < b {
        b = avg
      }
    }
    let denom = a.max(b)
    if denom > 0.0 {
      total += (b - a) / denom
    }
  }
  total / n.to_double()
}

///|
/// Minimum spanning tree over mutual-reachability distances computed via `@moongraph/tree`.
pub(all) struct MutualReachMst {
  edges : Array[(Int32, Int32, Double)]
  core_distances : Array[Double]
  total_weight : Double
}

///|
/// Build an HDBSCAN mutual-reachability MST reusing `@moongraph/tree.minimum_spanning`.
pub fn hdbscan_mst(
  x : @moonvec.NDArray,
  min_samples~ : Int32 = 3,
) -> MutualReachMst raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n < 2 {
    raise @spec.Refused::Shape("hdbscan_mst requires at least 2 samples")
  }
  if min_samples < 1 {
    raise @spec.Refused::Param("min_samples must be >= 1")
  }
  let dists = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let ri = row_slice(data, d, i)
    for j = i + 1; j < n; j = j + 1 {
      let dist = sq_dist(ri, row_slice(data, d, j)).sqrt()
      dists[i * n + j] = dist
      dists[j * n + i] = dist
    }
  }
  let k = if min_samples < n { min_samples } else { n - 1 }
  let core_distances = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let nbrs : Array[Double] = []
    for j = 0; j < n; j = j + 1 {
      if i != j {
        nbrs.push(dists[i * n + j])
      }
    }
    nbrs.sort()
    core_distances[i] = nbrs[k - 1]
  }
  let g : @moongraph.Graph[Int32, Double] = @moongraph.Graph::new(
    directed=false,
  )
  for i = 0; i < n; i = i + 1 {
    let _ = g.add_node(i)
  }
  for i = 0; i < n; i = i + 1 {
    for j = i + 1; j < n; j = j + 1 {
      let mr = core_distances[i].max(core_distances[j]).max(dists[i * n + j])
      let _ = g.add_edge(i, j, mr)
    }
  }
  let span = @tree.minimum_spanning(
    g,
    weight=g.weights(fn(w) { w }),
    kind=@tree.SpanningMethod::Kruskal,
  ) catch {
    e => raise @spec.Refused::Data(@debug.to_string(e))
  }
  let edges : Array[(Int32, Int32, Double)] = []
  for eid in span.edges {
    let (u, v) = g.endpoints(eid)
    edges.push((u, v, g.edge_data(eid)))
  }
  edges.sort_by(fn(a, b) {
    if a.2 < b.2 {
      -1
    } else if a.2 > b.2 {
      1
    } else {
      0
    }
  })
  { edges, core_distances, total_weight: span.weight, }
}

///|
/// Cut a mutual-reachability MST at `max_edge_weight` and label clusters of size >= `min_cluster_size`.
/// Noise points receive label `-1`.
pub fn hdbscan_cut_clusters(
  mst : MutualReachMst,
  n_samples : Int32,
  min_cluster_size~ : Int32 = 2,
  max_edge_weight~ : Double = 1.0e300,
) -> Array[Int32] {
  let parent = Array::makei(n_samples, fn(i) { i })
  let find = fn(start : Int32) -> Int32 {
    let mut r = start
    while parent[r] != r {
      r = parent[r]
    }
    let mut cur = start
    while parent[cur] != r {
      let nxt = parent[cur]
      parent[cur] = r
      cur = nxt
    }
    r
  }
  for e in mst.edges {
    if e.2 <= max_edge_weight {
      let ra = find(e.0)
      let rb = find(e.1)
      if ra != rb {
        parent[rb] = ra
      }
    }
  }
  let counts : Map[Int32, Int32] = Map([])
  for i = 0; i < n_samples; i = i + 1 {
    let r = find(i)
    counts[r] = counts.get(r).unwrap_or(0) + 1
  }
  let assign : Map[Int32, Int32] = Map([])
  let mut next_id = 0
  let labels = Array::make(n_samples, -1)
  for i = 0; i < n_samples; i = i + 1 {
    let r = find(i)
    if counts.get(r).unwrap_or(0) >= min_cluster_size {
      match assign.get(r) {
        Some(cid) => labels[i] = cid
        None => {
          assign[r] = next_id
          labels[i] = next_id
          next_id += 1
        }
      }
    }
  }
  labels
}
