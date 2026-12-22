// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Robust diagonal Mahalanobis covariance envelope (`EllipticEnv`) for outlier scoring.
pub struct EllipticEnv {
  medians : Array[Double]
  scales : Array[Double]
}

///|
/// Fit an `EllipticEnv` using per-feature median and MAD scale estimates.
pub fn EllipticEnv::fit(
  x : @moonvec.NDArray,
) -> EllipticEnv raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n == 0 || d == 0 {
    raise @spec.Refused::Shape("EllipticEnv::fit requires non-empty 2D input")
  }
  let medians = Array::make(d, 0.0)
  let scales = Array::make(d, 1.0)
  for j = 0; j < d; j = j + 1 {
    let col = Array::makei(n, i => data[i * d + j])
    col.sort()
    let med = col[n / 2]
    medians[j] = med
    let devs = col.map(v => (v - med).abs())
    devs.sort()
    let mad = devs[n / 2] * 1.4826
    scales[j] = if mad > 1.0e-8 { mad } else { 1.0 }
  }
  { medians, scales, }
}

///|
/// Score each sample by squared robust Mahalanobis distance (higher = more anomalous).
pub fn EllipticEnv::score_samples(
  self : EllipticEnv,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  Array::makei(n, i => {
    let mut s = 0.0
    for j = 0; j < d; j = j + 1 {
      let z = (data[i * d + j] - self.medians[j]) / self.scales[j]
      s += z * z
    }
    s
  })
}

///|
/// Empirical Cumulative Distribution-based Outlier Detection (`ECOD`, hyperparameter-free).
pub struct Ecod {
  sorted_cols : Array[Array[Double]]
  skews : Array[Double]
}

///|
/// Fit an `Ecod` detector on 2D data matrix `x`.
pub fn Ecod::fit(x : @moonvec.NDArray) -> Ecod raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n == 0 || d == 0 {
    raise @spec.Refused::Shape("Ecod::fit requires non-empty 2D input")
  }
  let sorted_cols : Array[Array[Double]] = []
  let skews : Array[Double] = []
  for j = 0; j < d; j = j + 1 {
    let col = Array::makei(n, i => data[i * d + j])
    let mut mean = 0.0
    for v in col {
      mean += v
    }
    mean /= n.to_double()
    let mut m2 = 0.0
    let mut m3 = 0.0
    for v in col {
      let df = v - mean
      m2 += df * df
      m3 += df * df * df
    }
    let sd = (m2 / n.to_double()).sqrt()
    let sk = if sd > 1.0e-12 {
      m3 / n.to_double() / (sd * sd * sd)
    } else {
      0.0
    }
    col.sort()
    sorted_cols.push(col)
    skews.push(sk)
  }
  { sorted_cols, skews, }
}

///|
/// Return the empirical CDF probability of `val` in sorted slice `col`.
fn ecdf_prob(col : Array[Double], val : Double) -> Double {
  let n = col.length()
  let mut cnt = 0
  for v in col {
    if v <= val {
      cnt += 1
    } else {
      break
    }
  }
  let p = cnt.to_double() / (n + 1).to_double()
  if p < 1.0e-6 {
    1.0e-6
  } else if p > 1.0 - 1.0e-6 {
    1.0 - 1.0e-6
  } else {
    p
  }
}

///|
/// Score samples with `ECOD` tail negative log-probabilities (higher = more anomalous).
pub fn Ecod::score_samples(
  self : Ecod,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  Array::makei(n, i => {
    let mut total = 0.0
    for j = 0; j < d; j = j + 1 {
      let p_left = ecdf_prob(self.sorted_cols[j], data[i * d + j])
      let p_right = 1.0 - p_left
      let o_left = -@math.ln(p_left)
      let o_right = -@math.ln(p_right)
      let o_skew = if self.skews[j] < 0.0 { o_left } else { o_right }
      let best = if o_left > o_right { o_left } else { o_right }
      total += if best > o_skew { best } else { o_skew }
    }
    total
  })
}

///|
/// Copula-Based Outlier Detection (`COPOD`, hyperparameter-free empirical copula tail sum).
pub struct Copod {
  ecod : Ecod
}

///|
/// Fit a `Copod` detector on 2D data matrix `x`.
pub fn Copod::fit(x : @moonvec.NDArray) -> Copod raise @spec.Refused {
  { ecod: Ecod::fit(x), }
}

///|
/// Score samples by summing empirical copula left/right/skewness tail surprises.
pub fn Copod::score_samples(
  self : Copod,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  self.ecod.score_samples(x)
}
