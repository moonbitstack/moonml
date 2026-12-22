// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Detect Tomek link boundary sample indices between binary classes `0` and `1` using `@neighbors.knn_graph`.
pub fn tomek_links(
  x : @moonvec.NDArray,
  y : ArrayView[Int32],
) -> Array[Int32] raise @spec.Refused {
  let (n, _, _) = @spec.to_flat_2d(x)
  if n != y.length() || n < 2 {
    raise @spec.Refused::Shape("tomek_links: mismatched rows")
  }
  let g = @neighbors.knn_graph(x, k=1)
  let drop : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    let j = g.indices[i][0]
    let ji = g.indices[j][0]
    if ji == i && y[i] != y[j] {
      drop.push(i)
    }
  }
  drop
}

///|
/// Borderline-SMOTE oversampling synthesizing points strictly near minority-majority boundaries.
pub fn border_smote(
  x : @moonvec.NDArray,
  y : ArrayView[Int32],
  minority_label~ : Int32 = 1,
  k~ : Int32 = 3,
  n_synthetic~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> (@moonvec.NDArray, Array[Int32]) raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n != y.length() || n < 2 || n_synthetic < 0 {
    raise @spec.Refused::Shape("border_smote: invalid shapes")
  }
  let eff_k = if k >= n { n - 1 } else { k }
  let g = @neighbors.knn_graph(x, k=eff_k)
  let border : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    if y[i] != minority_label {
      continue
    }
    let mut maj_cnt = 0
    for nb in g.indices[i] {
      if y[nb] != minority_label {
        maj_cnt += 1
      }
    }
    if maj_cnt > 0 && maj_cnt < eff_k {
      border.push(i)
    }
  }
  let seeds : Array[Int32] = if !border.is_empty() {
    border
  } else {
    let all_min : Array[Int32] = []
    for i = 0; i < n; i = i + 1 {
      if y[i] == minority_label {
        all_min.push(i)
      }
    }
    all_min
  }
  if seeds.is_empty() || n_synthetic == 0 {
    return (x, y.to_owned())
  }
  let out_x = data.copy()
  let out_y = y.to_owned()
  let mut state = seed * 6364136223846793005UL + 1442695040888963407UL
  for s = 0; s < n_synthetic; s = s + 1 {
    let a = seeds[s % seeds.length()]
    let b = seeds[(s + 1) % seeds.length()]
    state = state * 6364136223846793005UL + 1442695040888963407UL
    let lam = ((state >> 11) & 0x1FFFFFUL).to_double() / 2097152.0
    for j = 0; j < d; j = j + 1 {
      out_x.push(data[a * d + j] + lam * (data[b * d + j] - data[a * d + j]))
    }
    out_y.push(minority_label)
  }
  (@spec.from_flat_2d(n + n_synthetic, d, out_x), out_y)
}

///|
/// Compute ADASYN adaptive oversampling weights proportional to each minority point's majority neighbors.
pub fn adasyn_weights(
  x : @moonvec.NDArray,
  y : ArrayView[Int32],
  minority_label~ : Int32 = 1,
  k~ : Int32 = 3,
) -> Array[Double] raise @spec.Refused {
  let (n, _, _) = @spec.to_flat_2d(x)
  let eff_k = if k >= n { n - 1 } else { k }
  let g = @neighbors.knn_graph(x, k=eff_k)
  let raw : Array[Double] = []
  let mut tot = 0.0
  for i = 0; i < n; i = i + 1 {
    if y[i] == minority_label {
      let mut maj = 0
      for nb in g.indices[i] {
        if y[nb] != minority_label {
          maj += 1
        }
      }
      let w = maj.to_double() / eff_k.to_double()
      raw.push(w)
      tot += w
    }
  }
  if tot <= 1.0e-12 {
    return Array::make(raw.length(), 1.0 / raw.length().max(1).to_double())
  }
  raw.map(v => v / tot)
}
