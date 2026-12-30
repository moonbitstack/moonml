///|
/// Group fairness audit metrics (`Fairlearn`-style) over binary predictions and sensitive group labels.
#derive(Eq, @debug.Debug)
pub(all) struct FairnessReport {
  demographic_parity_diff : Double
  disparity_ratio : Double
  equalized_odds_diff : Double
}

///|
/// Compute demographic parity difference, disparate impact ratio, and equalized odds difference
/// across binary/integer protected groups.
pub fn fairness_audit(
  y_true : ArrayView[Int32],
  y_pred : ArrayView[Int32],
  groups : ArrayView[Int32],
) -> FairnessReport raise @spec.Refused {
  let n = y_true.length()
  if n == 0 || y_pred.length() != n || groups.length() != n {
    raise @spec.Refused::Shape("fairness_audit: array lengths must match")
  }
  let tot_g : Map[Int32, Int32] = Map([])
  let pos_pred_g : Map[Int32, Int32] = Map([])
  let pos_true_g : Map[Int32, Int32] = Map([])
  let neg_true_g : Map[Int32, Int32] = Map([])
  let tp_g : Map[Int32, Int32] = Map([])
  let fp_g : Map[Int32, Int32] = Map([])
  for i = 0; i < n; i = i + 1 {
    let g = groups[i]
    let yt = y_true[i]
    let yp = y_pred[i]
    tot_g[g] = tot_g.get(g).unwrap_or(0) + 1
    if yp == 1 {
      pos_pred_g[g] = pos_pred_g.get(g).unwrap_or(0) + 1
    }
    if yt == 1 {
      pos_true_g[g] = pos_true_g.get(g).unwrap_or(0) + 1
      if yp == 1 {
        tp_g[g] = tp_g.get(g).unwrap_or(0) + 1
      }
    } else {
      neg_true_g[g] = neg_true_g.get(g).unwrap_or(0) + 1
      if yp == 1 {
        fp_g[g] = fp_g.get(g).unwrap_or(0) + 1
      }
    }
  }
  let mut min_sr = 1.0
  let mut max_sr = 0.0
  let mut min_tpr = 1.0
  let mut max_tpr = 0.0
  let mut min_fpr = 1.0
  let mut max_fpr = 0.0
  for g, cnt in tot_g {
    let sr = pos_pred_g.get(g).unwrap_or(0).to_double() / cnt.to_double()
    if sr < min_sr {
      min_sr = sr
    }
    if sr > max_sr {
      max_sr = sr
    }
    let pt = pos_true_g.get(g).unwrap_or(0)
    if pt > 0 {
      let tpr = tp_g.get(g).unwrap_or(0).to_double() / pt.to_double()
      if tpr < min_tpr {
        min_tpr = tpr
      }
      if tpr > max_tpr {
        max_tpr = tpr
      }
    }
    let nt = neg_true_g.get(g).unwrap_or(0)
    if nt > 0 {
      let fpr = fp_g.get(g).unwrap_or(0).to_double() / nt.to_double()
      if fpr < min_fpr {
        min_fpr = fpr
      }
      if fpr > max_fpr {
        max_fpr = fpr
      }
    }
  }
  let dp_diff = (max_sr - min_sr).max(0.0).min(1.0)
  let ratio = if max_sr > 1.0e-12 { min_sr / max_sr } else { 1.0 }
  let eo_diff = (max_tpr - min_tpr).max(max_fpr - min_fpr).max(0.0).min(1.0)
  {
    demographic_parity_diff: dp_diff,
    disparity_ratio: ratio,
    equalized_odds_diff: eo_diff,
  }
}

///|
/// Post-hoc per-group threshold optimizer achieving demographic parity within `eps`
/// while maximizing binary classification accuracy.
pub fn fair_threshold_optimize(
  y_true : ArrayView[Int32],
  probs : ArrayView[Double],
  groups : ArrayView[Int32],
  eps~ : Double = 0.05,
  n_grid~ : Int32 = 21,
) -> Map[Int32, Double] raise @spec.Refused {
  let n = y_true.length()
  if n == 0 || probs.length() != n || groups.length() != n {
    raise @spec.Refused::Shape(
      "fair_threshold_optimize: array lengths must match",
    )
  }
  let g_rows : Map[Int32, Array[Int32]] = Map([])
  let mut tot_pos = 0
  for i = 0; i < n; i = i + 1 {
    let g = groups[i]
    match g_rows.get(g) {
      Some(arr) => arr.push(i)
      None => g_rows[g] = [i]
    }
    if probs[i] >= 0.5 {
      tot_pos += 1
    }
  }
  let target_rate = tot_pos.to_double() / n.to_double()
  let thresholds : Map[Int32, Double] = Map([])
  let steps = if n_grid < 5 { 5 } else { n_grid }
  for g, rows in g_rows {
    let mut best_thr = 0.5
    let mut best_score = -1.0e300
    for s = 0; s <= steps; s = s + 1 {
      let thr = s.to_double() / steps.to_double()
      let mut ok = 0
      let mut pos = 0
      for idx in rows {
        let p = if probs[idx] >= thr { 1 } else { 0 }
        if p == 1 {
          pos += 1
        }
        if p == y_true[idx] {
          ok += 1
        }
      }
      let acc = ok.to_double() / rows.length().to_double()
      let sr = pos.to_double() / rows.length().to_double()
      let gap = (sr - target_rate).abs()
      let penalty = if gap <= eps { 0.0 } else { 10.0 * (gap - eps) }
      let score = acc - penalty
      if score > best_score {
        best_score = score
        best_thr = thr
      }
    }
    thresholds[g] = best_thr
  }
  thresholds
}

///|
/// Apply learned per-group thresholds to raw probabilities to produce fair binary predictions.
pub fn apply_group_thresholds(
  probs : ArrayView[Double],
  groups : ArrayView[Int32],
  thresholds : Map[Int32, Double],
  default_thr~ : Double = 0.5,
) -> Array[Int32] {
  Array::makei(probs.length(), fn(i) {
    let thr = thresholds.get(groups[i]).unwrap_or(default_thr)
    if probs[i] >= thr {
      1
    } else {
      0
    }
  })
}

///|
/// Maximum absolute calibration error (`|mean(p) - mean(y)|`) across protected groups.
pub fn group_calibration_error(
  y_true : ArrayView[Int32],
  probs : ArrayView[Double],
  groups : ArrayView[Int32],
) -> Double raise @spec.Refused {
  let n = y_true.length()
  if n == 0 || probs.length() != n || groups.length() != n {
    raise @spec.Refused::Shape(
      "group_calibration_error: array lengths must match",
    )
  }
  let cnt : Map[Int32, Int32] = Map([])
  let sum_p : Map[Int32, Double] = Map([])
  let sum_y : Map[Int32, Double] = Map([])
  for i = 0; i < n; i = i + 1 {
    let g = groups[i]
    cnt[g] = cnt.get(g).unwrap_or(0) + 1
    sum_p[g] = sum_p.get(g).unwrap_or(0.0) + probs[i]
    sum_y[g] = sum_y.get(g).unwrap_or(0.0) + y_true[i].to_double()
  }
  let mut max_err = 0.0
  for g, c in cnt {
    let mp = sum_p.get(g).unwrap_or(0.0) / c.to_double()
    let my = sum_y.get(g).unwrap_or(0.0) / c.to_double()
    let e = (mp - my).abs()
    if e > max_err {
      max_err = e
    }
  }
  max_err
}

///|
/// Distribution-free Venn-Abers binary probability calibrator producing `(p0, p1)` intervals
/// via two isotonic regressions (PAVA) per calibration set.
pub struct VennAbersCalibrator {
  scores : Array[Double]
  labels : Array[Double]
}

///|
/// Fits a `VennAbersCalibrator` on calibration `scores` and binary `y_true` (`0`/`1`).
pub fn VennAbersCalibrator::fit(
  scores : ArrayView[Double],
  y_true : ArrayView[Int32],
) -> VennAbersCalibrator raise @spec.Refused {
  let n = scores.length()
  if n == 0 || y_true.length() != n {
    raise @spec.Refused::Shape(
      "VennAbersCalibrator::fit: array lengths must match",
    )
  }
  {
    scores: Array::makei(n, fn(i) { scores[i] }),
    labels: Array::makei(n, fn(i) { if y_true[i] > 0 { 1.0 } else { 0.0 } }),
  }
}

///|
/// Predict `(p0, p1)` calibrated probability interval for each score.
pub fn VennAbersCalibrator::predict_interval(
  self : VennAbersCalibrator,
  scores : ArrayView[Double],
) -> Array[(Double, Double)] raise @spec.Refused {
  let out : Array[(Double, Double)] = []
  for s in scores {
    let xs = self.scores.copy()
    let ys0 = self.labels.copy()
    let ys1 = self.labels.copy()
    xs.push(s)
    ys0.push(0.0)
    ys1.push(1.0)
    let iso0 = IsotonicRegression::new().fit(xs[:], ys0[:])
    let iso1 = IsotonicRegression::new().fit(xs[:], ys1[:])
    let p0 = iso0.predict([s][:])[0].max(0.0).min(1.0)
    let p1 = iso1.predict([s][:])[0].max(0.0).min(1.0)
    let lo = p0.min(p1)
    let hi = p0.max(p1)
    out.push((lo, hi))
  }
  out
}

///|
/// Predict point probability using the standard Venn-Abers rule `p1 / (1 - p0 + p1)`.
pub fn VennAbersCalibrator::predict_proba(
  self : VennAbersCalibrator,
  scores : ArrayView[Double],
) -> Array[Double] raise @spec.Refused {
  let ivs = self.predict_interval(scores)
  ivs.map(fn(pair) {
    let (p0, p1) = pair
    let denom = 1.0 - p0 + p1
    if denom > 1.0e-12 {
      p1 / denom
    } else {
      0.5 * (p0 + p1)
    }
  })
}

///|
/// LP-based fair post-hoc optimizer solving a `@moonopt/simplex` linear program to choose
/// per-group positive selection rates `r_g in [0, 1]` maximizing accuracy subject to
/// demographic parity `|r_g - r_ref| <= eps`.
pub fn fair_threshold_lp(
  y_true : ArrayView[Int32],
  probs : ArrayView[Double],
  groups : ArrayView[Int32],
  eps~ : Double = 0.05,
) -> Map[Int32, Double] raise @spec.Refused {
  let n = y_true.length()
  if n == 0 || probs.length() != n || groups.length() != n {
    raise @spec.Refused::Shape("fair_threshold_lp: array lengths must match")
  }
  let g_rows : Map[Int32, Array[Int32]] = Map([])
  let g_keys : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    let g = groups[i]
    match g_rows.get(g) {
      Some(arr) => arr.push(i)
      None => {
        g_rows[g] = [i]
        g_keys.push(g)
      }
    }
  }
  let m = @optspec.OptModel::new(sense=Maximize)
  let r_ref = m.add_var("r_ref", 0.0, 1.0)
  let sel_vars : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    let v = m.add_var("s_\{i}", 0.0, 1.0)
    let gain = if y_true[i] == 1 { probs[i] } else { -(1.0 - probs[i]) }
    m.set_obj_coeff(v, gain)
    sel_vars.push(v)
  }
  for g in g_keys {
    let rows = g_rows.get(g).unwrap_or([])
    let sz = rows.length().to_double()
    if sz <= 0.0 {
      continue
    }
    let upper : Array[(Int32, Double)] = [(r_ref, -1.0)]
    let lower : Array[(Int32, Double)] = [(r_ref, -1.0)]
    for idx in rows {
      upper.push((sel_vars[idx], 1.0 / sz))
      lower.push((sel_vars[idx], 1.0 / sz))
    }
    m.add_constraint("dp_hi_\{g}", upper, Le, eps)
    m.add_constraint("dp_lo_\{g}", lower, Ge, -eps)
  }
  let res = @simplex.solve_lp(m)
  let out : Map[Int32, Double] = Map([])
  for g in g_keys {
    let rows = g_rows.get(g).unwrap_or([])
    if rows.is_empty() {
      out[g] = 0.5
      continue
    }
    let rate = if res.status == @optspec.OptStatus::Optimal {
      let mut s = 0.0
      for idx in rows {
        s += res.x[sel_vars[idx]]
      }
      (s / rows.length().to_double()).max(0.0).min(1.0)
    } else {
      0.5
    }
    // Convert target positive selection rate to probability threshold quantile
    let gp = rows.map(fn(idx) { probs[idx] })
    gp.sort()
    let cut_idx = ((1.0 - rate) * (gp.length() - 1).to_double())
      .round()
      .to_int()
      .max(0)
      .min(gp.length() - 1)
    out[g] = gp[cut_idx]
  }
  out
}
