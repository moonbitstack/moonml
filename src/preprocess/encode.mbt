///|
/// Impute `NaN` entries using the mean of their `k` nearest neighbors (`@neighbors.knn_graph`).
pub fn knn_impute(
  x : @moonvec.NDArray,
  k~ : Int32 = 3,
) -> @moonvec.NDArray raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let col_means = Array::make(d, 0.0)
  for j = 0; j < d; j = j + 1 {
    let mut s = 0.0
    let mut c = 0
    for i = 0; i < n; i = i + 1 {
      let v = data[i * d + j]
      if !v.is_nan() {
        s += v
        c = c + 1
      }
    }
    col_means[j] = if c > 0 { s / c.to_double() } else { 0.0 }
  }
  let filled = Array::makei(n * d, fn(idx) {
    if data[idx].is_nan() {
      col_means[idx % d]
    } else {
      data[idx]
    }
  })
  let g = @neighbors.knn_graph(@spec.from_flat_2d(n, d, filled), k~)
  let out = filled.copy()
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < d; j = j + 1 {
      if data[i * d + j].is_nan() {
        let mut s = 0.0
        let mut c = 0
        for nb in g.indices[i] {
          let v = data[nb * d + j]
          if !v.is_nan() {
            s += v
            c = c + 1
          }
        }
        if c > 0 {
          out[i * d + j] = s / c.to_double()
        }
      }
    }
  }
  @spec.from_flat_2d(n, d, out)
}

///|
/// Fold-internal SMOTE oversampling generating synthetic minority-class samples via `@neighbors.knn_graph`.
pub fn smote(
  x : @moonvec.NDArray,
  y : Array[Int32],
  minority_class~ : Int32 = 1,
  n_synthetic~ : Int32 = 5,
  k~ : Int32 = 3,
  seed~ : UInt64 = 42UL,
) -> (@moonvec.NDArray, Array[Int32]) raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let min_rows : Array[Int32] = []
  for i = 0; i < n && i < y.length(); i = i + 1 {
    if y[i] == minority_class {
      min_rows.push(i)
    }
  }
  if min_rows.length() < 2 || n_synthetic <= 0 {
    return (x, y.copy())
  }
  let mx = @spec.subset_rows(x, min_rows)
  let (_, _, mdata) = @spec.to_flat_2d(mx)
  let eff_k = if k >= min_rows.length() { min_rows.length() - 1 } else { k }
  let g = @neighbors.knn_graph(mx, k=eff_k)
  let sb = Bytes::makei(8, fn(i) { ((seed >> (i * 8)) & 0xFFUL).to_byte() })
  let rng = @moonrand.seeded(sb)
  let out_data = data.copy()
  let out_y = y.copy()
  for _s = 0; _s < n_synthetic; _s = _s + 1 {
    let a = @moonrand.randrange(rng, min_rows.length().to_int64()).to_int()
    let nb_idx = @moonrand.randrange(rng, eff_k.to_int64()).to_int()
    let b = g.indices[a][nb_idx]
    let lam = @moonrand.random(rng)
    for j = 0; j < d; j = j + 1 {
      let va = mdata[a * d + j]
      let vb = mdata[b * d + j]
      out_data.push(va + lam * (vb - va))
    }
    out_y.push(minority_class)
  }
  (@spec.from_flat_2d(n + n_synthetic, d, out_data), out_y)
}
