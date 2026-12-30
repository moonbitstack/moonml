// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Adjusted Rand Index delegated directly to `@moonstat/metrics`.
pub fn ari(
  y_true : ArrayView[Int32],
  y_pred : ArrayView[Int32],
) -> Double raise @spec.Refused {
  @stat_metrics.adjusted_rand_index(y_true, y_pred) catch {
    e => raise @spec.Refused::Param(e.message())
  }
}

///|
/// Normalized Mutual Information delegated directly to `@moonstat/metrics`.
pub fn nmi(
  y_true : ArrayView[Int32],
  y_pred : ArrayView[Int32],
) -> Double raise @spec.Refused {
  @stat_metrics.normalized_mutual_info(y_true, y_pred) catch {
    e => raise @spec.Refused::Param(e.message())
  }
}

///|
/// V-measure score `(homogeneity, completeness, v_measure)` delegated to `@moonstat/metrics`.
pub fn v_measure(
  y_true : ArrayView[Int32],
  y_pred : ArrayView[Int32],
  beta~ : Double = 1.0,
) -> Double raise @spec.Refused {
  let r = @stat_metrics.v_measure_score(y_true, y_pred, beta~) catch {
    e => raise @spec.Refused::Param(e.message())
  }
  r.v_measure
}

///|
/// Calinski-Harabasz variance ratio index (higher indicates better separated clusters).
pub fn calinski_harabasz(
  x : @moonvec.NDArray,
  labels : ArrayView[Int32],
) -> Double raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n != labels.length() || n < 3 {
    raise @spec.Refused::Shape("calinski_harabasz: need matching rows >= 3")
  }
  let gmean = Array::make(d, 0.0)
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      gmean[j] += data[i * d + j]
    }
  }
  for j = 0; j < d; j = j + 1 {
    gmean[j] /= n.to_double()
  }
  let groups : Map[Int32, Array[Int32]] = Map([])
  for i = 0; i < n; i = i + 1 {
    let lbl = labels[i]
    match groups.get(lbl) {
      Some(arr) => arr.push(i)
      None => groups[lbl] = [i]
    }
  }
  let k = groups.length()
  if k < 2 || k >= n {
    raise @spec.Refused::Param("calinski_harabasz: require 2 <= clusters < n")
  }
  let mut bgss = 0.0
  let mut wgss = 0.0
  for _, idxs in groups {
    let nk = idxs.length().to_double()
    let cmean = Array::make(d, 0.0)
    for idx in idxs {
      for j = 0; j < d; j = j + 1 {
        cmean[j] += data[idx * d + j]
      }
    }
    for j = 0; j < d; j = j + 1 {
      cmean[j] /= nk
      let diff = cmean[j] - gmean[j]
      bgss += nk * diff * diff
    }
    for idx in idxs {
      for j = 0; j < d; j = j + 1 {
        let diff = data[idx * d + j] - cmean[j]
        wgss += diff * diff
      }
    }
  }
  if wgss <= 1.0e-15 {
    return 1.0e12
  }
  bgss / (k - 1).to_double() / (wgss / (n - k).to_double())
}

///|
/// Davies-Bouldin index (lower indicates better cluster compactness and separation).
pub fn davies_bouldin(
  x : @moonvec.NDArray,
  labels : ArrayView[Int32],
) -> Double raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n != labels.length() || n < 2 {
    raise @spec.Refused::Shape("davies_bouldin: invalid input")
  }
  let groups : Map[Int32, Array[Int32]] = Map([])
  for i = 0; i < n; i = i + 1 {
    let lbl = labels[i]
    match groups.get(lbl) {
      Some(arr) => arr.push(i)
      None => groups[lbl] = [i]
    }
  }
  let centers : Array[Array[Double]] = []
  let scatter : Array[Double] = []
  for _, idxs in groups {
    let nk = idxs.length().to_double()
    let cm = Array::make(d, 0.0)
    for idx in idxs {
      for j = 0; j < d; j = j + 1 {
        cm[j] += data[idx * d + j]
      }
    }
    for j = 0; j < d; j = j + 1 {
      cm[j] /= nk
    }
    let mut s = 0.0
    for idx in idxs {
      let mut d2 = 0.0
      for j = 0; j < d; j = j + 1 {
        let df = data[idx * d + j] - cm[j]
        d2 += df * df
      }
      s += d2.sqrt()
    }
    centers.push(cm)
    scatter.push(s / nk)
  }
  let k = centers.length()
  if k < 2 {
    raise @spec.Refused::Param("davies_bouldin: need at least 2 clusters")
  }
  let mut sum_r = 0.0
  for i = 0; i < k; i = i + 1 {
    let mut max_r = 0.0
    for j = 0; j < k; j = j + 1 {
      if i == j {
        continue
      }
      let mut d2 = 0.0
      for c = 0; c < d; c = c + 1 {
        let df = centers[i][c] - centers[j][c]
        d2 += df * df
      }
      let dist = d2.sqrt()
      let r = if dist > 1.0e-12 {
        (scatter[i] + scatter[j]) / dist
      } else {
        1.0e12
      }
      if r > max_r {
        max_r = r
      }
    }
    sum_r += max_r
  }
  sum_r / k.to_double()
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
