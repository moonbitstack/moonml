///|
/// Confusion matrix `mat[true_label][pred_label]`.
pub fn confusion_matrix(
  y_true : Array[Int32],
  y_pred : Array[Int32],
  n_classes~ : Int32 = 2,
) -> Array[Array[Int32]] raise Refused {
  if y_true.length() != y_pred.length() || y_true.length() == 0 {
    raise Refused::Shape("confusion_matrix: length mismatch")
  }
  if n_classes <= 0 {
    raise Refused::Param("confusion_matrix: n_classes must be > 0")
  }
  let mat = Array::makei(n_classes, _ => Array::make(n_classes, 0))
  for i = 0; i < y_true.length(); i = i + 1 {
    let t = y_true[i]
    let p = y_pred[i]
    if t < 0 || t >= n_classes || p < 0 || p >= n_classes {
      raise Refused::Param("confusion_matrix: label out of bounds")
    }
    mat[t][p] = mat[t][p] + 1
  }
  mat
}

///|
/// Binary `(precision, recall, f1)` for `pos_label`.
pub fn precision_recall_f1(
  y_true : Array[Int32],
  y_pred : Array[Int32],
  pos_label~ : Int32 = 1,
) -> (Double, Double, Double) raise Refused {
  if y_true.length() != y_pred.length() || y_true.length() == 0 {
    raise Refused::Shape("precision_recall_f1: length mismatch")
  }
  let mut tp = 0
  let mut fp = 0
  let mut fn_ = 0
  for i = 0; i < y_true.length(); i = i + 1 {
    let t = y_true[i] == pos_label
    let p = y_pred[i] == pos_label
    if t && p {
      tp += 1
    } else if !t && p {
      fp += 1
    } else if t && !p {
      fn_ += 1
    }
  }
  let prec = if tp + fp == 0 {
    0.0
  } else {
    tp.to_double() / (tp + fp).to_double()
  }
  let rec = if tp + fn_ == 0 {
    0.0
  } else {
    tp.to_double() / (tp + fn_).to_double()
  }
  let f1 = if prec + rec == 0.0 { 0.0 } else { 2.0 * prec * rec / (prec + rec) }
  (prec, rec, f1)
}

///|
/// Multi-class cross-entropy log loss from probability matrix `[n_samples, n_classes]`.
pub fn log_loss(
  y_true : Array[Int32],
  proba : @moonvec.NDArray,
) -> Double raise Refused {
  let (n, c, pdata) = to_flat_2d(proba)
  if n != y_true.length() {
    raise Refused::Shape("log_loss: row mismatch")
  }
  let eps = 1.0e-15
  let mut s = 0.0
  for i = 0; i < n; i = i + 1 {
    let cls = y_true[i]
    if cls < 0 || cls >= c {
      raise Refused::Param("log_loss: class out of bounds")
    }
    let raw = pdata[i * c + cls]
    let p = if raw < eps {
      eps
    } else if raw > 1.0 - eps {
      1.0 - eps
    } else {
      raw
    }
    s -= @math.ln(p)
  }
  s / n.to_double()
}

///|
/// Binary ROC-AUC score computed via the Mann-Whitney U rank statistic (ties receive average rank).
pub fn roc_auc_score(
  y_true : Array[Int32],
  scores : Array[Double],
) -> Double raise Refused {
  let n = y_true.length()
  if n != scores.length() || n < 2 {
    raise Refused::Shape("roc_auc_score: invalid lengths")
  }
  let mut n_pos = 0
  let mut n_neg = 0
  for y in y_true {
    if y == 1 {
      n_pos += 1
    } else {
      n_neg += 1
    }
  }
  if n_pos == 0 || n_neg == 0 {
    raise Refused::Param(
      "roc_auc_score: requires both positive and negative labels",
    )
  }
  let pairs : Array[(Double, Int32)] = Array::makei(n, i => {
    (scores[i], y_true[i])
  })
  pairs.sort_by((a, b) => a.0.compare(b.0))
  let mut pos_rank_sum = 0.0
  let mut i = 0
  while i < n {
    let mut j = i + 1
    while j < n && pairs[j].0 == pairs[i].0 {
      j += 1
    }
    let avg_rank = 0.5 * ((i + 1).to_double() + j.to_double())
    for k = i; k < j; k = k + 1 {
      if pairs[k].1 == 1 {
        pos_rank_sum += avg_rank
      }
    }
    i = j
  }
  let np = n_pos.to_double()
  let nn = n_neg.to_double()
  (pos_rank_sum - np * (np + 1.0) / 2.0) / (np * nn)
}

///|
/// Seeded `(train_idx, test_idx)` split.
pub fn train_test_split_idx(
  n : Int32,
  test_ratio~ : Double = 0.2,
  seed~ : Int32 = 42,
) -> (Array[Int32], Array[Int32]) raise Refused {
  if n < 2 || test_ratio <= 0.0 || test_ratio >= 1.0 {
    raise Refused::Param("train_test_split_idx: invalid n or test_ratio")
  }
  let idx = Array::makei(n, i => i)
  let seed_bytes = Bytes::makei(4, i => ((seed >> (i * 8)) & 0xFF).to_byte())
  let rng = @moonrand.seeded(seed_bytes)
  @moonrand.shuffle(rng, idx)
  let mut n_test = (n.to_double() * test_ratio).to_int()
  if n_test < 1 {
    n_test = 1
  }
  if n_test >= n {
    n_test = n - 1
  }
  let test_idx : Array[Int32] = []
  let train_idx : Array[Int32] = []
  for i = 0; i < n; i = i + 1 {
    if i < n_test {
      test_idx.push(idx[i])
    } else {
      train_idx.push(idx[i])
    }
  }
  (train_idx, test_idx)
}

///|
/// Stratified K-fold split preserving approximate class proportions in every fold.
pub fn stratified_kfold_split(
  y : Array[Int32],
  k : Int32,
  seed~ : Int32 = 42,
) -> Array[(Array[Int32], Array[Int32])] raise Refused {
  let n = y.length()
  if k < 2 || k > n {
    raise Refused::Param("stratified_kfold_split: k must be in 2..=n")
  }
  let buckets : Map[Int32, Array[Int32]] = Map([])
  for i = 0; i < n; i = i + 1 {
    let cls = y[i]
    match buckets.get(cls) {
      Some(arr) => arr.push(i)
      None => buckets[cls] = [i]
    }
  }
  let fold_val : Array[Array[Int32]] = Array::makei(k, _ => [])
  let seed_bytes = Bytes::makei(4, i => ((seed >> (i * 8)) & 0xFF).to_byte())
  let rng = @moonrand.seeded(seed_bytes)
  let keys : Array[Int32] = []
  for cls, _ in buckets {
    keys.push(cls)
  }
  keys.sort()
  let mut offset = 0
  for cls in keys {
    let arr = buckets[cls]
    @moonrand.shuffle(rng, arr)
    for idx in arr {
      fold_val[offset % k].push(idx)
      offset += 1
    }
  }
  let folds : Array[(Array[Int32], Array[Int32])] = []
  for f = 0; f < k; f = f + 1 {
    let val_set : Map[Int32, Bool] = Map([])
    for v in fold_val[f] {
      val_set[v] = true
    }
    let tr_idx : Array[Int32] = []
    for i = 0; i < n; i = i + 1 {
      if val_set.get(i) is None {
        tr_idx.push(i)
      }
    }
    folds.push((tr_idx, fold_val[f]))
  }
  folds
}

///|
/// Pipeline chaining a `Transformer` with a `Classifier`.
pub struct ClassifierPipeline[T, C] {
  transformer : T
  classifier : C
}

///|
/// Creates a classifier pipeline from an unfitted transformer and classifier.
pub fn[T, C] ClassifierPipeline::new(
  transformer : T,
  classifier : C,
) -> ClassifierPipeline[T, C] {
  { transformer, classifier, }
}

///|
pub fn[T : Transformer, C : Classifier] ClassifierPipeline::fit(
  self : ClassifierPipeline[T, C],
  x : @moonvec.NDArray,
  y : Array[Int32],
) -> ClassifierPipeline[T, C] raise Refused {
  let ft = T::fit(self.transformer, x)
  let xt = T::transform(ft, x)
  let fc = C::fit(self.classifier, xt, y)
  { transformer: ft, classifier: fc, }
}

///|
pub fn[T : Transformer, C : Classifier] ClassifierPipeline::predict(
  self : ClassifierPipeline[T, C],
  x : @moonvec.NDArray,
) -> Array[Int32] raise Refused {
  let xt = T::transform(self.transformer, x)
  C::predict(self.classifier, xt)
}

///|
pub fn[T : Transformer, C : Classifier] ClassifierPipeline::predict_proba(
  self : ClassifierPipeline[T, C],
  x : @moonvec.NDArray,
) -> @moonvec.NDArray raise Refused {
  let xt = T::transform(self.transformer, x)
  C::predict_proba(self.classifier, xt)
}
