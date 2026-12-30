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
