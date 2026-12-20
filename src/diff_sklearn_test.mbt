///|
fn ml_close(a : Double, b : Double, tol : Double) -> Unit {
  if (a - b).abs() > tol {
    abort("expected \{b}, got \{a} (diff=\{(a - b).abs()} > \{tol})")
  }
}

///|
fn ml_arr_close(
  got : Array[Double],
  want : Array[Double],
  tol : Double,
) -> Unit {
  if got.length() != want.length() {
    abort("length mismatch: \{got.length()} vs \{want.length()}")
  }
  for i = 0; i < got.length(); i = i + 1 {
    ml_close(got[i], want[i], tol)
  }
}

///|
test "sklearn 1.8.0 parity: MinMaxScaler transform and inverse_transform" {
  let x = @moonml.matrix([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 100.0]])
  let sc = @moonml.minmax_scaler(min_val=0.0, max_val=1.0).fit(x)
  let tx = sc.transform(x)
  ml_arr_close(
    tx.to_doubles(),
    [
      0.0, 0.0, 0.3333333333333333, 0.11111111111111112, 0.6666666666666667, 0.22222222222222227,
      1.0, 1.0,
    ],
    1.0e-9,
  )
  ml_arr_close(sc.inverse_transform(tx).to_doubles(), x.to_doubles(), 1.0e-9)
}

///|
test "sklearn 1.8.0 parity: RobustScaler transform and inverse_transform" {
  let x = @moonml.matrix([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 100.0]])
  let sc = @moonml.robust_scaler().fit(x)
  let tx = sc.transform(x)
  ml_arr_close(
    tx.to_doubles(),
    [
      -1.0, -0.5, -0.3333333333333333, -0.16666666666666666, 0.3333333333333333,
      0.16666666666666666, 1.0, 2.5,
    ],
    1.0e-9,
  )
  ml_arr_close(sc.inverse_transform(tx).to_doubles(), x.to_doubles(), 1.0e-9)
}

///|
test "sklearn 1.8.0 parity: PolynomialFeatures degree=2 include_bias=true" {
  let x = @moonml.matrix([[2.0, 3.0], [-1.0, 4.0]])
  let pf = @moonml.poly_features(degree=2, include_bias=true).fit(x)
  ml_arr_close(
    pf.transform(x).to_doubles(),
    [1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 1.0, -1.0, 4.0, 1.0, -4.0, 16.0],
    1.0e-12,
  )
}

///|
test "sklearn 1.8.0 parity: StandardScaler inverse_transform" {
  let x = @moonml.matrix([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
  let (sc, tx) = @moonml.standard_scaler().fit_transform(x)
  ml_arr_close(sc.inverse_transform(tx).to_doubles(), x.to_doubles(), 1.0e-9)
}

///|
test "sklearn 1.8.0 parity: confusion_matrix" {
  let yt : Array[Int32] = [0, 0, 1, 1, 1, 0, 1, 0]
  let yp : Array[Int32] = [0, 1, 1, 1, 0, 0, 1, 0]
  let cm = @spec.confusion_matrix(yt, yp, n_classes=2)
  assert_eq(cm[0][0], 3)
  assert_eq(cm[0][1], 1)
  assert_eq(cm[1][0], 1)
  assert_eq(cm[1][1], 3)
}

///|
test "sklearn 1.8.0 parity: precision_recall_f1" {
  let yt : Array[Int32] = [0, 0, 1, 1, 1, 0, 1, 0]
  let yp : Array[Int32] = [0, 1, 1, 1, 0, 0, 1, 0]
  let (p, r, f1) = @spec.precision_recall_f1(yt, yp, pos_label=1)
  ml_close(p, 0.75, 1.0e-12)
  ml_close(r, 0.75, 1.0e-12)
  ml_close(f1, 0.75, 1.0e-12)
}

///|
test "sklearn 1.8.0 parity: roc_auc_score" {
  let yt : Array[Int32] = [0, 0, 1, 1, 1, 0, 1, 0]
  let scores = [0.1, 0.6, 0.9, 0.8, 0.4, 0.2, 0.7, 0.3]
  ml_close(@spec.roc_auc_score(yt, scores), 0.9375, 1.0e-12)
}

///|
test "sklearn 1.8.0 parity: log_loss" {
  let yt : Array[Int32] = [0, 0, 1, 1, 1, 0, 1, 0]
  let proba = @moonml.matrix([
    [0.9, 0.1],
    [0.4, 0.6],
    [0.1, 0.9],
    [0.2, 0.8],
    [0.6, 0.4],
    [0.8, 0.2],
    [0.3, 0.7],
    [0.7, 0.3],
  ])
  ml_close(@spec.log_loss(yt, proba), 0.4003674356962309, 1.0e-9)
}

///|
test "sklearn 1.8.0 parity: GaussianNB predict_proba" {
  let x = @moonml.matrix([
    [1.0, 1.0],
    [1.2, 0.8],
    [0.8, 1.2],
    [5.0, 5.0],
    [5.2, 4.8],
    [4.8, 5.2],
  ])
  let y : Array[Int32] = [0, 0, 0, 1, 1, 1]
  let gnb = @moonml.gaussian_nb().fit(x, y)
  let q = @moonml.matrix([[1.1, 0.9], [4.9, 5.1], [3.0, 3.0]])
  let probs = gnb.predict_proba(q).to_doubles()
  ml_close(probs[0], 1.0, 1.0e-9)
  ml_close(probs[3], 1.0, 1.0e-9)
  ml_close(probs[4], 0.5, 1.0e-9)
  ml_close(probs[5], 0.5, 1.0e-9)
  assert_eq(gnb.predict(q)[0], 0)
  assert_eq(gnb.predict(q)[1], 1)
}

///|
test "sklearn 1.8.0 parity: PCA inverse_transform" {
  let x = @moonml.matrix([
    [1.0, 2.0, 3.0],
    [2.0, 4.0, 5.0],
    [3.0, 5.0, 7.0],
    [4.0, 8.0, 9.0],
  ])
  let pca = @moonml.pca(n_components=2).fit(x)
  let z = pca.transform(x)
  ml_arr_close(pca.inverse_transform(z).to_doubles(), x.to_doubles(), 1.0e-6)
}

///|
test "sklearn 1.8.0 parity: silhouette_score" {
  let x = @moonml.matrix([
    [0.0, 0.0],
    [0.2, 0.1],
    [0.1, -0.1],
    [5.0, 5.0],
    [5.2, 4.9],
    [4.9, 5.1],
  ])
  let labels : Array[Int32] = [0, 0, 0, 1, 1, 1]
  ml_close(@cluster.silhouette_score(x, labels), 0.9688132190215621, 1.0e-9)
}
