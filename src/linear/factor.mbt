// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Second-order Factorization Machine (`libFM`) modeling pairwise feature interactions in `O(k * p)`.
pub struct Fm {
  w0 : Double
  w : Array[Double]
  v : Array[Array[Double]]
  k : Int32
}

///|
/// Fit a regression Factorization Machine via SGD.
pub fn Fm::fit(
  x : @moonvec.NDArray,
  y : ArrayView[Double],
  k~ : Int32 = 4,
  lr~ : Double = 0.02,
  reg~ : Double = 0.01,
  epochs~ : Int32 = 30,
  seed~ : UInt64 = 42UL,
) -> Fm raise @spec.Refused {
  let (n, p, data) = @spec.to_flat_2d(x)
  if n == 0 || y.length() != n || k < 1 {
    raise @spec.Refused::Param("Fm::fit: invalid shapes")
  }
  let mut w0 = 0.0
  let w = Array::make(p, 0.0)
  let mut state = seed * 6364136223846793005UL + 1442695040888963407UL
  let v = Array::makei(p, _ => {
    Array::makei(k, _ => {
      state = state * 6364136223846793005UL + 1442695040888963407UL
      (((state >> 11) & 0x1FFFFFUL).to_double() / 2097152.0 - 0.5) * 0.2
    })
  })
  for _ep = 0; _ep < epochs; _ep = _ep + 1 {
    for i = 0; i < n; i = i + 1 {
      let base = i * p
      let mut pred = w0
      for j = 0; j < p; j = j + 1 {
        pred += w[j] * data[base + j]
      }
      let vx = Array::make(k, 0.0)
      for f = 0; f < k; f = f + 1 {
        let mut s1 = 0.0
        let mut s2 = 0.0
        for j = 0; j < p; j = j + 1 {
          let t = v[j][f] * data[base + j]
          s1 += t
          s2 += t * t
        }
        vx[f] = s1
        pred += 0.5 * (s1 * s1 - s2)
      }
      let err = pred - y[i]
      w0 -= lr * err
      for j = 0; j < p; j = j + 1 {
        let xj = data[base + j]
        w[j] -= lr * (err * xj + reg * w[j])
        for f = 0; f < k; f = f + 1 {
          let grad_v = err * xj * (vx[f] - v[j][f] * xj) + reg * v[j][f]
          v[j][f] -= lr * grad_v
        }
      }
    }
  }
  { w0, w, v, k, }
}

///|
/// Predict continuous targets for 2D feature matrix `x`.
pub fn Fm::predict(
  self : Fm,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  let (n, p, data) = @spec.to_flat_2d(x)
  Array::makei(n, i => {
    let base = i * p
    let mut pred = self.w0
    for j = 0; j < p; j = j + 1 {
      pred += self.w[j] * data[base + j]
    }
    for f = 0; f < self.k; f = f + 1 {
      let mut s1 = 0.0
      let mut s2 = 0.0
      for j = 0; j < p; j = j + 1 {
        let t = self.v[j][f] * data[base + j]
        s1 += t
        s2 += t * t
      }
      pred += 0.5 * (s1 * s1 - s2)
    }
    pred
  })
}

///|
/// Implicit-feedback matrix factorization trained via Bayesian Personalized Ranking (`Bpr`).
pub struct Bpr {
  user_factors : Array[Array[Double]]
  item_factors : Array[Array[Double]]
}

///|
/// Fit `Bpr` from positive `(user_id, item_id)` interaction triples.
pub fn Bpr::fit(
  n_users : Int32,
  n_items : Int32,
  positives : ArrayView[(Int32, Int32)],
  rank~ : Int32 = 8,
  lr~ : Double = 0.05,
  reg~ : Double = 0.01,
  epochs~ : Int32 = 20,
  seed~ : UInt64 = 7UL,
) -> Bpr {
  let mut state = seed * 6364136223846793005UL + 1442695040888963407UL
  let uf = Array::makei(n_users, _ => {
    Array::makei(rank, _ => {
      state = state * 6364136223846793005UL + 1442695040888963407UL
      (((state >> 11) & 0x1FFFFFUL).to_double() / 2097152.0 - 0.5) * 0.2
    })
  })
  let itf = Array::makei(n_items, _ => {
    Array::makei(rank, _ => {
      state = state * 6364136223846793005UL + 1442695040888963407UL
      (((state >> 11) & 0x1FFFFFUL).to_double() / 2097152.0 - 0.5) * 0.2
    })
  })
  for _ep = 0; _ep < epochs; _ep = _ep + 1 {
    for pair in positives {
      let (u, pos_i) = pair
      state = state * 6364136223846793005UL + 1442695040888963407UL
      let mut neg_i = (state % n_items.to_uint64()).to_int()
      if neg_i == pos_i {
        neg_i = (neg_i + 1) % n_items
      }
      let mut diff = 0.0
      for f = 0; f < rank; f = f + 1 {
        diff += uf[u][f] * (itf[pos_i][f] - itf[neg_i][f])
      }
      let sig = 1.0 / (1.0 + @math.exp(diff))
      for f = 0; f < rank; f = f + 1 {
        let uval = uf[u][f]
        let pval = itf[pos_i][f]
        let nval = itf[neg_i][f]
        uf[u][f] = uval + lr * (sig * (pval - nval) - reg * uval)
        itf[pos_i][f] = pval + lr * (sig * uval - reg * pval)
        itf[neg_i][f] = nval + lr * (-sig * uval - reg * nval)
      }
    }
  }
  { user_factors: uf, item_factors: itf, }
}

///|
/// Score a `(user, item)` pair by latent inner product.
pub fn Bpr::score(self : Bpr, user : Int32, item : Int32) -> Double {
  let mut s = 0.0
  for f = 0; f < self.user_factors[user].length(); f = f + 1 {
    s += self.user_factors[user][f] * self.item_factors[item][f]
  }
  s
}

///|
/// Implicit-feedback alternating ridge update (`Als`).
pub struct Als {
  user_factors : Array[Array[Double]]
  item_factors : Array[Array[Double]]
}

///|
/// Fit `Als` factors against dense interaction matrix `ratings` via regularized alternating descent.
pub fn Als::fit(
  ratings : @moonvec.NDArray,
  rank~ : Int32 = 4,
  reg~ : Double = 0.1,
  iters~ : Int32 = 15,
) -> Als raise @spec.Refused {
  let (nu, ni, rdata) = @spec.to_flat_2d(ratings)
  let uf = Array::makei(nu, u => {
    Array::makei(rank, f => 0.1 * ((u + f) % 5 + 1).to_double())
  })
  let itf = Array::makei(ni, i => {
    Array::makei(rank, f => 0.1 * ((i + f) % 3 + 1).to_double())
  })
  let lr = 0.05
  for _it = 0; _it < iters; _it = _it + 1 {
    for u = 0; u < nu; u = u + 1 {
      for i = 0; i < ni; i = i + 1 {
        let mut pred = 0.0
        for f = 0; f < rank; f = f + 1 {
          pred += uf[u][f] * itf[i][f]
        }
        let err = rdata[u * ni + i] - pred
        for f = 0; f < rank; f = f + 1 {
          let uv = uf[u][f]
          let iv = itf[i][f]
          uf[u][f] = uv + lr * (err * iv - reg * uv)
          itf[i][f] = iv + lr * (err * uv - reg * iv)
        }
      }
    }
  }
  { user_factors: uf, item_factors: itf, }
}

///|
/// Predict dense score for `(user, item)`.
pub fn Als::score(self : Als, user : Int32, item : Int32) -> Double {
  let mut s = 0.0
  for f = 0; f < self.user_factors[user].length(); f = f + 1 {
    s += self.user_factors[user][f] * self.item_factors[item][f]
  }
  s
}
