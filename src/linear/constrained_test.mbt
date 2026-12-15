///|
test "BoxConstrainedLinear enforces non-negative bounds (NNLS)" {
  // True: y = 2*x0 - 3*x1 + 1, but w >= 0 constrains w1 to 0.
  let x = @spec.matrix_from_rows([
    [1.0, 0.0],
    [2.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [2.0, 2.0],
    [3.0, 1.0],
  ])
  let y = [3.0, 5.0, -2.0, 0.0, -1.0, 4.0]
  let m = @linear.BoxConstrainedLinear::new(lb=0.0, ub=10.0, l2=1.0e-4).fit(
    x, y,
  )
  assert_true(m.fitted)
  assert_true(m.coef[0] > 0.5)
  assert_true(m.coef[1] >= 0.0 && m.coef[1] <= 1.0e-3)
  let preds = m.predict(x)
  assert_eq(preds.length(), 6)
}

///|
test "BoxConstrainedLinear recovers unconstrained linear fit" {
  let x = @spec.matrix_from_rows([[1.0], [2.0], [3.0], [4.0]])
  let y = [3.0, 5.0, 7.0, 9.0]
  let m = @linear.BoxConstrainedLinear::new().fit(x, y)
  assert_true((m.coef[0] - 2.0).abs() < 1.0e-2)
  assert_true((m.intercept - 1.0).abs() < 1.0e-2)
}

///|
test "BoxConstrainedLinear rejects invalid params" {
  let bad : Result[@linear.BoxConstrainedLinear, @spec.Refused] = Ok(
    @linear.BoxConstrainedLinear::new(lb=5.0, ub=1.0),
  ) catch {
    e => Err(e)
  }
  assert_true(bad is Err(_))
}
