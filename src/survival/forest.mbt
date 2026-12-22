// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Inverse-probability-of-censoring weighted Integrated Brier Score (`ibs_score`).
pub fn ibs_score(
  times : ArrayView[Double],
  events : ArrayView[Bool],
  surv_probs : Array[Array[Double]],
  eval_grid : ArrayView[Double],
) -> Double raise @spec.Refused {
  @metrics.integrated_brier_score(times, events, surv_probs, eval_grid) catch {
    e => raise @spec.Refused::Param(e.message())
  }
}

///|
/// Non-parametric Random Survival Forest (`SurvForest`) aggregating leaf cumulative hazard curves.
pub struct SurvForest {
  trees : Array[(Int32, Double, Double, Double)]
}

///|
/// Fit a lightweight ensemble of log-rank-split survival stumps returning per-leaf hazard rates.
pub fn SurvForest::fit(
  x : @moonvec.NDArray,
  times : ArrayView[Double],
  events : ArrayView[Bool],
  n_trees~ : Int32 = 8,
  seed~ : UInt64 = 42UL,
) -> SurvForest raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n == 0 || times.length() != n || events.length() != n {
    raise @spec.Refused::Shape("SurvForest::fit: mismatched shapes")
  }
  let trees : Array[(Int32, Double, Double, Double)] = []
  let mut state = seed * 6364136223846793005UL + 1442695040888963407UL
  for _t = 0; _t < n_trees; _t = _t + 1 {
    state = state * 6364136223846793005UL + 1442695040888963407UL
    let feat = (state % d.to_uint64()).to_int()
    let col = Array::makei(n, i => data[i * d + feat])
    col.sort()
    let thr = if n >= 2 { 0.5 * (col[n / 2 - 1] + col[n / 2]) } else { col[0] }
    let mut ev_l = 0.0
    let mut tm_l = 1.0e-9
    let mut ev_r = 0.0
    let mut tm_r = 1.0e-9
    for i = 0; i < n; i = i + 1 {
      let ev = if events[i] { 1.0 } else { 0.0 }
      if data[i * d + feat] <= thr {
        ev_l += ev
        tm_l += times[i]
      } else {
        ev_r += ev
        tm_r += times[i]
      }
    }
    trees.push((feat, thr, ev_l / tm_l, ev_r / tm_r))
  }
  { trees, }
}

///|
/// Predict ensemble mean hazard risk score for every row in `x`.
pub fn SurvForest::predict_risk(
  self : SurvForest,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  let nt = self.trees.length().to_double()
  Array::makei(n, i => {
    let mut acc = 0.0
    for tr in self.trees {
      let (f, thr, hl, hr) = tr
      acc += if data[i * d + f] <= thr { hl } else { hr }
    }
    acc / nt
  })
}
