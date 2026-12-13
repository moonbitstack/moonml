///|
test "formal_ridge_shrinkage_monotonicity" {
  let x = @moonml.matrix([
    [1.0, 2.0],
    [2.0, 1.0],
    [3.0, 4.0],
    [4.0, 3.0],
    [5.0, 6.0],
    [6.0, 5.0],
  ])
  let y : Array[Double] = [5.2, 4.9, 11.1, 10.8, 17.3, 16.9]
  let m1 = @moonml.ridge(alpha=0.01).fit(x, y)
  let m2 = @moonml.ridge(alpha=1.0).fit(x, y)
  let m3 = @moonml.ridge(alpha=10.0).fit(x, y)
  let norm1 = m1.coef[0] * m1.coef[0] + m1.coef[1] * m1.coef[1]
  let norm2 = m2.coef[0] * m2.coef[0] + m2.coef[1] * m2.coef[1]
  let norm3 = m3.coef[0] * m3.coef[0] + m3.coef[1] * m3.coef[1]
  assert_true(norm3 <= norm2 + 1.0e-12)
  assert_true(norm2 <= norm1 + 1.0e-12)
}

///|
test "formal_logistic_simplex_and_pca_orthogonality" {
  let xc = @moonml.matrix([[-2.0, -1.5], [-1.8, -2.1], [1.5, 1.8], [2.1, 1.4]])
  let yc : Array[Int32] = [0, 0, 1, 1]
  let clf = @moonml.logistic(c=1.0).fit(xc, yc)
  let probs = clf.predict_proba(xc)
  for i = 0; i < 4; i = i + 1 {
    let p0 = @spec.get2d(probs, i, 0)
    let p1 = @spec.get2d(probs, i, 1)
    assert_true(p0 > 0.0 && p0 < 1.0)
    assert_true(p1 > 0.0 && p1 < 1.0)
    assert_true((p0 + p1 - 1.0).abs() < 1.0e-12)
  }

  let x_pca = @moonml.matrix([
    [1.0, 2.0],
    [2.0, 1.0],
    [3.0, 4.0],
    [4.0, 3.0],
    [5.0, 6.0],
    [6.0, 5.0],
  ])
  let pca = @moonml.pca(n_components=2).fit(x_pca)
  let c0 = pca.components[0]
  let c1 = pca.components[1]
  let dot = c0[0] * c1[0] + c0[1] * c1[1]
  let n0 = c0[0] * c0[0] + c0[1] * c0[1]
  let n1 = c1[0] * c1[0] + c1[1] * c1[1]
  assert_true(dot.abs() < 1.0e-9)
  assert_true((n0 - 1.0).abs() < 1.0e-9)
  assert_true((n1 - 1.0).abs() < 1.0e-9)
  let sum_ratio = pca.explained_variance_ratio[0] +
    pca.explained_variance_ratio[1]
  assert_true((sum_ratio - 1.0).abs() < 1.0e-9)
}

///|
test "formal_domain_errors_rejected" {
  let bad_ridge = Ok(@moonml.ridge(alpha=-1.0)) catch { e => Err(e) }
  assert_true(bad_ridge is Err(_))

  let bad_knn = Ok(@moonml.knn_regressor(k=0)) catch { e => Err(e) }
  assert_true(bad_knn is Err(_))

  let unfitted = Ok(
    @moonml.ridge(alpha=1.0).predict(@moonml.matrix([[1.0, 2.0]])),
  ) catch {
    e => Err(e)
  }
  assert_true(unfitted is Err(_))
}
