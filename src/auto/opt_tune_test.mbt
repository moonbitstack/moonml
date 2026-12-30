///|
test "tune_ridge_cfo finds low-MSE Ridge alpha via moonopt/bo CfoOptimizer" {
  let x = @spec.matrix_from_rows([
    [1.0, 2.0],
    [2.0, 4.0],
    [3.0, 6.0],
    [4.0, 8.0],
    [5.0, 10.0],
    [6.0, 12.0],
  ])
  let y = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
  let tuned = @auto.tune_ridge_cfo(x, y, alpha_max=10.0, folds=3, max_trials=20)
  assert_true(tuned.best_alpha >= 1.0e-4 && tuned.best_alpha <= 10.0)
  assert_true(tuned.best_cv_mse < 1.0)
  let pred = tuned.model.predict(x)
  assert_eq(pred.length(), 6)
}
