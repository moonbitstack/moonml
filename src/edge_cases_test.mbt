///|
test "KNeighborsClassifier across Flat, KdTree, Hnsw and IvfPq backends" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.1, 0.1],
    [0.2, 0.0],
    [0.1, 0.2],
    [5.0, 5.0],
    [5.1, 4.9],
    [4.9, 5.2],
    [5.2, 5.1],
  ])
  let y : Array[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
  let backends = [
    @neighbors.IndexBackend::Flat,
    @neighbors.IndexBackend::KdTree,
    @neighbors.IndexBackend::Hnsw,
    @neighbors.IndexBackend::IvfPq,
  ]
  for bk in backends {
    let clf = @neighbors.KNeighborsClassifier::new(k=3, backend=bk).fit(x, y)
    assert_eq(clf.predict(@moonml.matrix([[0.05, 0.05], [5.05, 5.05]])), [0, 1])
  }
}

///|
test "MinMaxScaler custom range [-1, 1]" {
  let x = @moonml.matrix([[10.0, 0.0], [20.0, 5.0], [30.0, 10.0]])
  let sc = @moonml.minmax_scaler(min_val=-1.0, max_val=1.0).fit(x)
  let tx = sc.transform(x)
  ml_arr_close(tx.to_doubles(), [-1.0, -1.0, 0.0, 0.0, 1.0, 1.0], 1.0e-12)
  ml_arr_close(sc.inverse_transform(tx).to_doubles(), x.to_doubles(), 1.0e-12)
}

///|
test "PolynomialFeatures degree=1 include_bias=false identity" {
  let x = @moonml.matrix([[2.0, -3.0], [4.0, 5.0]])
  let pf = @moonml.poly_features(degree=1, include_bias=false).fit(x)
  ml_arr_close(pf.transform(x).to_doubles(), x.to_doubles(), 1.0e-12)
}

///|
test "confusion_matrix 3-class sum equals sample count" {
  let yt : Array[Int32] = [0, 1, 2, 0, 1, 2, 2]
  let yp : Array[Int32] = [0, 2, 2, 0, 1, 1, 2]
  let cm = @spec.confusion_matrix(yt, yp, n_classes=3)
  let mut tot = 0
  for row in cm {
    for v in row {
      tot += v
    }
  }
  assert_eq(tot, yt.length())
  assert_eq(cm[0][0], 2)
  assert_eq(cm[2][2], 2)
}

///|
test "log_loss clips exact 0/1 probabilities safely" {
  let yt : Array[Int32] = [0, 1]
  let p = @moonml.matrix([[1.0, 0.0], [0.0, 1.0]])
  assert_true(@spec.log_loss(yt, p) < 1.0e-12)
}

///|
test "roc_auc_score handles tied scores accurately" {
  let yt : Array[Int32] = [0, 1, 0, 1]
  let scores = [0.5, 0.5, 0.5, 0.5]
  ml_close(@spec.roc_auc_score(yt, scores), 0.5, 1.0e-12)
}

///|
test "StandardScaler constant column avoids divide-by-zero" {
  let x = @moonml.matrix([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])
  let (_, tx) = @moonml.standard_scaler().fit_transform(x)
  for v in tx.to_doubles() {
    assert_true(v.is_finite())
  }
}

///|
test "SVC rejects invalid hyperparameters and mismatched shapes" {
  let mut caught = 0
  try {
    let _ = @moonml.svc(c=-1.0)
  } catch {
    _ => caught += 1
  }
  try {
    let clf = @moonml.svc(c=1.0).fit(@moonml.matrix([[0.0, 0.0], [1.0, 1.0]]), [
      0, 1,
    ])
    let _ = clf.predict(@moonml.matrix([[0.0, 0.0, 0.0]]))
  } catch {
    _ => caught += 1
  }
  assert_eq(caught, 2)
}

///|
test "GMM rejects rows < n_components and mismatched predict dim" {
  let mut caught = 0
  try {
    let _ = @moonml.gmm(n_components=4).fit(
      @moonml.matrix([[0.0, 0.0], [1.0, 1.0]]),
    )
  } catch {
    _ => caught += 1
  }
  try {
    let g = @moonml.gmm(n_components=2).fit(
      @moonml.matrix([[0.0, 0.0], [5.0, 5.0]]),
    )
    let _ = g.predict(@moonml.matrix([[1.0]]))
  } catch {
    _ => caught += 1
  }
  assert_eq(caught, 2)
}

///|
test "AgglomerativeClustering rejects n_clusters <= 0 or > n_samples" {
  let mut caught = 0
  try {
    let _ = @moonml.agglomerative(n_clusters=0)
  } catch {
    _ => caught += 1
  }
  try {
    let _ = @moonml.agglomerative(n_clusters=5).fit_predict(
      @moonml.matrix([[0.0], [1.0]]),
    )
  } catch {
    _ => caught += 1
  }
  assert_eq(caught, 2)
}
