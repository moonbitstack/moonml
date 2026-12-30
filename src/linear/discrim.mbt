///|
fn ledoit_wolf_cov(
  rows : Array[Array[Double]],
  p : Int32,
  shrinkage : Double?,
) -> Array[Array[Double]] {
  let n = rows.length()
  let nf = if n > 1 { (n - 1).to_double() } else { 1.0 }
  let cov = Array::makei(p, fn(_) { Array::make(p, 0.0) })
  for r in rows {
    for a = 0; a < p; a = a + 1 {
      for b = 0; b < p; b = b + 1 {
        cov[a][b] += r[a] * r[b]
      }
    }
  }
  let mut trace = 0.0
  for a = 0; a < p; a = a + 1 {
    for b = 0; b < p; b = b + 1 {
      cov[a][b] /= nf
    }
    trace += cov[a][a]
  }
  let mu = trace / p.to_double()
  let shrink = match shrinkage {
    Some(s) => s.max(0.0).min(1.0)
    None => {
      let mut delta = 0.0
      for a = 0; a < p; a = a + 1 {
        for b = 0; b < p; b = b + 1 {
          let t = cov[a][b] - (if a == b { mu } else { 0.0 })
          delta += t * t
        }
      }
      if delta <= 1.0e-15 || n <= 1 {
        0.5
      } else {
        let mut beta_bar = 0.0
        for r in rows {
          let mut norm2 = 0.0
          for a = 0; a < p; a = a + 1 {
            for b = 0; b < p; b = b + 1 {
              let t = r[a] * r[b] - cov[a][b]
              norm2 += t * t
            }
          }
          beta_bar += norm2
        }
        beta_bar /= (n * n).to_double()
        (beta_bar / delta).max(0.0).min(1.0)
      }
    }
  }
  for a = 0; a < p; a = a + 1 {
    for b = 0; b < p; b = b + 1 {
      let target = if a == b { mu } else { 0.0 }
      cov[a][b] = (1.0 - shrink) * cov[a][b] + shrink * target
      if a == b {
        cov[a][b] = cov[a][b].max(1.0e-6)
      }
    }
  }
  cov
}

///|
fn mat_vec_mul(
  mat : Array[Array[Double]],
  vec : Array[Double],
) -> Array[Double] {
  Array::makei(mat.length(), fn(i) {
    let mut s = 0.0
    for j = 0; j < vec.length(); j = j + 1 {
      s += mat[i][j] * vec[j]
    }
    s
  })
}

///|
fn vec_dot(a : Array[Double], b : Array[Double]) -> Double {
  let mut s = 0.0
  for i = 0; i < a.length() && i < b.length(); i = i + 1 {
    s += a[i] * b[i]
  }
  s
}

///|
/// Linear Discriminant Analysis (`LDA`) with Ledoit-Wolf shrinkage covariance so
/// high-dimensional `p > n` problems remain full-rank and invertible.
pub struct Lda {
  shrinkage : Double?
  classes : Array[Int32]
  priors : Array[Double]
  means : Array[Array[Double]]
  inv_cov : Array[Array[Double]]
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates an unfitted `Lda` classifier; `shrinkage=None` selects automatic Ledoit-Wolf shrinkage.
pub fn Lda::new(shrinkage~ : Double? = None) -> Lda {
  {
    shrinkage,
    classes: [],
    priors: [],
    means: [],
    inv_cov: [],
    in_dim: 0,
    fitted: false,
  }
}

///|
pub impl @spec.Classifier for Lda with fn fit(self, x, y) {
  let (n, p, data) = @spec.to_flat_2d(x)
  if y.length() != n {
    raise @spec.Shape("Lda: X and y length mismatch")
  }
  let classes : Array[Int32] = []
  for lbl in y {
    if !classes.contains(lbl) {
      classes.push(lbl)
    }
  }
  classes.sort()
  let k = classes.length()
  let counts = Array::make(k, 0)
  let means = Array::makei(k, fn(_) { Array::make(p, 0.0) })
  for i = 0; i < n; i = i + 1 {
    let mut c = 0
    for j = 0; j < k; j = j + 1 {
      if classes[j] == y[i] {
        c = j
        break
      }
    }
    counts[c] += 1
    for j = 0; j < p; j = j + 1 {
      means[c][j] += data[i * p + j]
    }
  }
  for c = 0; c < k; c = c + 1 {
    for j = 0; j < p; j = j + 1 {
      means[c][j] /= counts[c].to_double().max(1.0)
    }
  }
  let centered : Array[Array[Double]] = Array::makei(n, fn(i) {
    let mut c = 0
    for j = 0; j < k; j = j + 1 {
      if classes[j] == y[i] {
        c = j
        break
      }
    }
    Array::makei(p, fn(j) { data[i * p + j] - means[c][j] })
  })
  let cov = ledoit_wolf_cov(centered, p, self.shrinkage)
  let inv_cov = invert_spd(cov)
  let priors = counts.map(fn(cnt) { cnt.to_double() / n.to_double() })
  {
    shrinkage: self.shrinkage,
    classes,
    priors,
    means,
    inv_cov,
    in_dim: p,
    fitted: true,
  }
}

///|
pub impl @spec.Classifier for Lda with fn predict_proba(self, x) {
  if !self.fitted {
    raise @spec.NotFitted("Lda is not fitted")
  }
  let (n, p, data) = @spec.to_flat_2d(x)
  if p != self.in_dim {
    raise @spec.Shape("Lda: feature dimension mismatch")
  }
  let k = self.classes.length()
  let out = Array::make(n * k, 0.0)
  for i = 0; i < n; i = i + 1 {
    let row = Array::makei(p, fn(j) { data[i * p + j] })
    let logits = Array::makei(k, fn(c) {
      let w = mat_vec_mul(self.inv_cov, self.means[c])
      vec_dot(row, w) -
      0.5 * vec_dot(self.means[c], w) +
      @math.ln(self.priors[c].max(1.0e-12))
    })
    let probs = softmax_row(logits, 0, k)
    for c = 0; c < k; c = c + 1 {
      out[i * k + c] = probs[c]
    }
  }
  @spec.from_flat_2d(n, k, out)
}

///|
pub impl @spec.Classifier for Lda with fn predict(self, x) {
  let probs = @spec.Classifier::predict_proba(self, x)
  let (n, k, pdata) = @spec.to_flat_2d(probs)
  Array::makei(n, fn(i) {
    let mut best_c = 0
    let mut best_p = pdata[i * k]
    for c = 1; c < k; c = c + 1 {
      if pdata[i * k + c] > best_p {
        best_p = pdata[i * k + c]
        best_c = c
      }
    }
    self.classes[best_c]
  })
}

///|
/// Quadratic Discriminant Analysis (`QDA`) with per-class regularized covariance matrices.
pub struct Qda {
  reg : Double
  classes : Array[Int32]
  priors : Array[Double]
  means : Array[Array[Double]]
  inv_covs : Array[Array[Array[Double]]]
  in_dim : Int32
  fitted : Bool
}

///|
/// Creates an unfitted `Qda` classifier with diagonal covariance regularization `reg`.
pub fn Qda::new(reg~ : Double = 0.05) -> Qda raise @spec.Refused {
  if reg < 0.0 || reg > 1.0 {
    raise @spec.Param("Qda: reg must be in [0, 1]")
  }
  {
    reg,
    classes: [],
    priors: [],
    means: [],
    inv_covs: [],
    in_dim: 0,
    fitted: false,
  }
}

///|
pub impl @spec.Classifier for Qda with fn fit(self, x, y) {
  let (n, p, data) = @spec.to_flat_2d(x)
  if y.length() != n {
    raise @spec.Shape("Qda: X and y length mismatch")
  }
  let classes : Array[Int32] = []
  for lbl in y {
    if !classes.contains(lbl) {
      classes.push(lbl)
    }
  }
  classes.sort()
  let k = classes.length()
  let priors = Array::make(k, 0.0)
  let means : Array[Array[Double]] = []
  let inv_covs : Array[Array[Array[Double]]] = []
  for c = 0; c < k; c = c + 1 {
    let rows : Array[Array[Double]] = []
    let mu = Array::make(p, 0.0)
    for i = 0; i < n; i = i + 1 {
      if y[i] == classes[c] {
        let r = Array::makei(p, fn(j) { data[i * p + j] })
        rows.push(r)
        for j = 0; j < p; j = j + 1 {
          mu[j] += r[j]
        }
      }
    }
    let cnt = rows.length().to_double().max(1.0)
    priors[c] = rows.length().to_double() / n.to_double()
    for j = 0; j < p; j = j + 1 {
      mu[j] /= cnt
    }
    let centered = rows.map(fn(r) { Array::makei(p, fn(j) { r[j] - mu[j] }) })
    let cov = ledoit_wolf_cov(centered, p, Some(self.reg))
    inv_covs.push(invert_spd(cov))
    means.push(mu)
  }
  { reg: self.reg, classes, priors, means, inv_covs, in_dim: p, fitted: true, }
}

///|
pub impl @spec.Classifier for Qda with fn predict_proba(self, x) {
  if !self.fitted {
    raise @spec.NotFitted("Qda is not fitted")
  }
  let (n, p, data) = @spec.to_flat_2d(x)
  let k = self.classes.length()
  let out = Array::make(n * k, 0.0)
  for i = 0; i < n; i = i + 1 {
    let logits = Array::makei(k, fn(c) {
      let diff = Array::makei(p, fn(j) { data[i * p + j] - self.means[c][j] })
      let z = mat_vec_mul(self.inv_covs[c], diff)
      -0.5 * vec_dot(diff, z) + @math.ln(self.priors[c].max(1.0e-12))
    })
    let probs = softmax_row(logits, 0, k)
    for c = 0; c < k; c = c + 1 {
      out[i * k + c] = probs[c]
    }
  }
  @spec.from_flat_2d(n, k, out)
}

///|
pub impl @spec.Classifier for Qda with fn predict(self, x) {
  let probs = @spec.Classifier::predict_proba(self, x)
  let (n, k, pdata) = @spec.to_flat_2d(probs)
  Array::makei(n, fn(i) {
    let mut best_c = 0
    let mut best_p = pdata[i * k]
    for c = 1; c < k; c = c + 1 {
      if pdata[i * k + c] > best_p {
        best_p = pdata[i * k + c]
        best_c = c
      }
    }
    self.classes[best_c]
  })
}
