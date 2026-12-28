///|
fn sq_dist(a : Array[Double], b : Array[Double]) -> Double {
  let mut s = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    let d = a[i] - b[i]
    s += d * d
  }
  s
}

///|
/// K-means clustering with seeded k-means++ initialisation and Lloyd iterations.
pub struct KMeans {
  k : Int32
  max_iter : Int32
  seed : Int32
  centroids : Array[Array[Double]]
  labels : Array[Int32]
  inertia : Double
  fitted : Bool
}

///|
/// Creates an unfitted k-means model with `k` clusters (default `2`), `max_iter` (default `100`) and `seed` (default `42`).
pub fn KMeans::new(
  k~ : Int32 = 2,
  max_iter~ : Int32 = 100,
  seed~ : Int32 = 42,
) -> KMeans raise @spec.Refused {
  if k <= 0 || max_iter <= 0 {
    raise @spec.Refused::Param("invalid KMeans parameters")
  }
  KMeans::{
    k,
    max_iter,
    seed,
    centroids: [],
    labels: [],
    inertia: 0.0,
    fitted: false,
  }
}

///|
fn row_slice(data : Array[Double], cols : Int32, row : Int32) -> Array[Double] {
  let base = row * cols
  Array::makei(cols, fn(j) { data[base + j] })
}

///|
pub fn KMeans::fit(
  self : KMeans,
  x : @moonvec.NDArray,
) -> KMeans raise @spec.Refused {
  let (n_rows, n_cols, data) = @spec.to_flat_2d(x)
  if n_rows < self.k {
    raise @spec.Refused::Shape("rows < k in KMeans")
  }
  let rng = @moonrand.seeded(
    Bytes::makei(4, fn(i) { ((self.seed >> (i * 8)) & 0xFF).to_byte() }),
  )
  let centroids : Array[Array[Double]] = []
  let first = @moonrand.randrange(rng, n_rows.to_int64()).to_int()
  centroids.push(row_slice(data, n_cols, first))
  for _c = 1; _c < self.k; _c = _c + 1 {
    let mut best_i = 0
    let mut best_d = -1.0
    for i = 0; i < n_rows; i = i + 1 {
      let ri = row_slice(data, n_cols, i)
      let mut min_d = sq_dist(ri, centroids[0])
      for j = 1; j < centroids.length(); j = j + 1 {
        let d = sq_dist(ri, centroids[j])
        if d < min_d {
          min_d = d
        }
      }
      if min_d > best_d {
        best_d = min_d
        best_i = i
      }
    }
    centroids.push(row_slice(data, n_cols, best_i))
  }
  let labels = Array::make(n_rows, 0)
  let mut inertia = 0.0
  for _it = 0; _it < self.max_iter; _it = _it + 1 {
    let mut changed = false
    inertia = 0.0
    for i = 0; i < n_rows; i = i + 1 {
      let ri = row_slice(data, n_cols, i)
      let mut best_c = 0
      let mut best_d = sq_dist(ri, centroids[0])
      for c = 1; c < self.k; c = c + 1 {
        let d = sq_dist(ri, centroids[c])
        if d < best_d {
          best_d = d
          best_c = c
        }
      }
      if labels[i] != best_c {
        labels[i] = best_c
        changed = true
      }
      inertia += best_d
    }
    let sums = Array::makei(self.k, fn(_) { Array::make(n_cols, 0.0) })
    let counts = Array::make(self.k, 0)
    for i = 0; i < n_rows; i = i + 1 {
      let c = labels[i]
      counts[c] += 1
      let base = i * n_cols
      for j = 0; j < n_cols; j = j + 1 {
        sums[c][j] += data[base + j]
      }
    }
    for c = 0; c < self.k; c = c + 1 {
      if counts[c] > 0 {
        let cnt = counts[c].to_double()
        for j = 0; j < n_cols; j = j + 1 {
          centroids[c][j] = sums[c][j] / cnt
        }
      }
    }
    if !changed {
      break
    }
  }
  KMeans::{
    k: self.k,
    max_iter: self.max_iter,
    seed: self.seed,
    centroids,
    labels,
    inertia,
    fitted: true,
  }
}

///|
pub fn KMeans::predict(
  self : KMeans,
  x : @moonvec.NDArray,
) -> Array[Int32] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("KMeans is not fitted")
  }
  let (n_rows, n_cols, data) = @spec.to_flat_2d(x)
  let out = Array::make(n_rows, 0)
  for i = 0; i < n_rows; i = i + 1 {
    let ri = row_slice(data, n_cols, i)
    let mut best_c = 0
    let mut best_d = sq_dist(ri, self.centroids[0])
    for c = 1; c < self.k; c = c + 1 {
      let d = sq_dist(ri, self.centroids[c])
      if d < best_d {
        best_d = d
        best_c = c
      }
    }
    out[i] = best_c
  }
  out
}

///|
/// Density-based spatial clustering of applications with noise.
pub struct DBSCAN {
  eps : Double
  min_samples : Int32
  labels : Array[Int32]
}

///|
/// Creates a DBSCAN configurator with neighbourhood radius `eps` (default `0.5`) and `min_samples` (default `5`).
pub fn DBSCAN::new(
  eps~ : Double = 0.5,
  min_samples~ : Int32 = 5,
) -> DBSCAN raise @spec.Refused {
  if eps <= 0.0 || min_samples < 1 {
    raise @spec.Refused::Param("invalid DBSCAN parameters")
  }
  DBSCAN::{ eps, min_samples, labels: [], }
}

///|
fn region_query(
  n : Int32,
  cols : Int32,
  data : Array[Double],
  idx : Int32,
  eps2 : Double,
) -> Array[Int32] {
  let ri = row_slice(data, cols, idx)
  let out : Array[Int32] = []
  for j = 0; j < n; j = j + 1 {
    if sq_dist(ri, row_slice(data, cols, j)) <= eps2 {
      out.push(j)
    }
  }
  out
}

///|
/// Clusters `x` and returns labels where `-1` marks noise points.
pub fn DBSCAN::fit_predict(self : DBSCAN, x : @moonvec.NDArray) -> Array[Int32] {
  let (n, cols, data) = @spec.to_flat_2d(x) catch { _ => return [] }
  let eps2 = self.eps * self.eps
  let labels = Array::make(n, -2)
  let mut cid = 0
  for i = 0; i < n; i = i + 1 {
    if labels[i] != -2 {
      continue
    }
    let nbrs = region_query(n, cols, data, i, eps2)
    if nbrs.length() < self.min_samples {
      labels[i] = -1
      continue
    }
    labels[i] = cid
    let queue = nbrs.copy()
    let mut q_idx = 0
    while q_idx < queue.length() {
      let p = queue[q_idx]
      q_idx += 1
      if labels[p] == -1 {
        labels[p] = cid
      }
      if labels[p] != -2 {
        continue
      }
      labels[p] = cid
      let pn = region_query(n, cols, data, p, eps2)
      if pn.length() >= self.min_samples {
        for q in pn {
          queue.push(q)
        }
      }
    }
    cid += 1
  }
  labels
}

///|
/// Principal component analysis fitted by covariance eigendecomposition; stores mean, components and explained variance ratios.
pub struct PCA {
  n_components : Int32
  mean : Array[Double]
  components : Array[Array[Double]]
  explained_variance_ratio : Array[Double]
  fitted : Bool
}

///|
/// Creates an unfitted PCA transformer with `n_components` components (default `2`).
pub fn PCA::new(n_components~ : Int32 = 2) -> PCA raise @spec.Refused {
  if n_components <= 0 {
    raise @spec.Refused::Param("n_components must be > 0")
  }
  PCA::{
    n_components,
    mean: [],
    components: [],
    explained_variance_ratio: [],
    fitted: false,
  }
}

///|
pub fn PCA::fit(self : PCA, x : @moonvec.NDArray) -> PCA raise @spec.Refused {
  let (n, p, data) = @spec.to_flat_2d(x)
  if self.n_components > p {
    raise @spec.Refused::Param("n_components exceeds feature dim")
  }
  let nf = n.to_double()
  let mean = Array::make(p, 0.0)
  for j = 0; j < p; j = j + 1 {
    let mut s = 0.0
    for i = 0; i < n; i = i + 1 {
      s += data[i * p + j]
    }
    mean[j] = s / nf
  }
  let cov = Array::make(p * p, 0.0)
  let denom = if n > 1 { (n - 1).to_double() } else { 1.0 }
  for j = 0; j < p; j = j + 1 {
    for k = j; k < p; k = k + 1 {
      let mut s = 0.0
      for i = 0; i < n; i = i + 1 {
        let base = i * p
        s += (data[base + j] - mean[j]) * (data[base + k] - mean[k])
      }
      let v = s / denom
      cov[j * p + k] = v
      cov[k * p + j] = v
    }
  }
  let cov_arr = @moonvec.array(cov) catch {
    _ => raise @spec.Refused::Shape("moonvec array error")
  }
  let cov_nd = @moonvec.reshape(cov_arr, [p, p]) catch {
    _ => raise @spec.Refused::Shape("moonvec reshape error")
  }
  let (evals_nd, evecs_nd) = @linalg.eigh(cov_nd) catch {
    _ => raise @spec.Refused::Convergence("linalg eigh error")
  }
  let evals = evals_nd.to_doubles() catch {
    _ => raise @spec.Refused::Shape("moonvec to_doubles error")
  }
  let evecs = evecs_nd.to_doubles() catch {
    _ => raise @spec.Refused::Shape("moonvec to_doubles error")
  }
  let order = Array::makei(p, fn(i) { i })
  order.sort_by(fn(a, b) {
    if evals[a] > evals[b] {
      -1
    } else if evals[a] < evals[b] {
      1
    } else {
      0
    }
  })
  let mut total_var = 0.0
  for ev in evals {
    if ev > 0.0 {
      total_var += ev
    }
  }
  let comps : Array[Array[Double]] = []
  let ratios : Array[Double] = []
  for c = 0; c < self.n_components; c = c + 1 {
    let col = order[c]
    let vec = Array::makei(p, fn(row) { evecs[row * p + col] })
    comps.push(vec)
    ratios.push(if total_var > 0.0 { evals[col] / total_var } else { 0.0 })
  }
  PCA::{
    n_components: self.n_components,
    mean,
    components: comps,
    explained_variance_ratio: ratios,
    fitted: true,
  }
}

///|
pub fn PCA::transform(
  self : PCA,
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted("PCA is not fitted")
  }
  let (n_rows, n_cols, data) = @spec.to_flat_2d(x)
  if n_cols != self.mean.length() {
    raise @spec.Refused::Shape("feature dimension mismatch")
  }
  let out = Array::make(n_rows * self.n_components, 0.0)
  for i = 0; i < n_rows; i = i + 1 {
    let base = i * n_cols
    for c = 0; c < self.n_components; c = c + 1 {
      let mut s = 0.0
      for j = 0; j < n_cols; j = j + 1 {
        s += (data[base + j] - self.mean[j]) * self.components[c][j]
      }
      out[i * self.n_components + c] = s
    }
  }
  @spec.from_flat_2d(n_rows, self.n_components, out)
}

///|
pub impl @spec.Transformer for PCA with fn fit(self, x) {
  self.fit(x)
}

///|
pub impl @spec.Transformer for PCA with fn transform(self, x) {
  self.transform(x)
}

///|
/// 1D Elementary Cellular Automaton step (Wolfram rule 0..255).
pub fn ca_step_1d(state : Array[Int32], rule : Int32) -> Array[Int32] {
  let n = state.length()
  if n == 0 {
    return []
  }
  let next = Array::make(n, 0)
  for i = 0; i < n; i = i + 1 {
    let l = state[(i - 1 + n) % n]
    let c = state[i]
    let r = state[(i + 1) % n]
    let pat = (l << 2) | (c << 1) | r
    next[i] = (rule >> pat) & 1
  }
  next
}
