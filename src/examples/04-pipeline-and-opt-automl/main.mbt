///|
fn main {
  try {
    let x = @moonml.matrix([
      [0.0, 1.0],
      [1.0, 2.0],
      [2.0, 3.0],
      [3.0, 4.0],
      [4.0, 5.0],
      [5.0, 6.0],
      [6.0, 7.0],
      [7.0, 8.0],
    ])
    let y : Array[Double] = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]
    let pipe = @spec.Pipeline::new(
      @moonml.minmax_scaler(),
      @moonml.ridge(alpha=0.1),
    ).fit(x, y)
    let tuned = @automl.tune_ridge_pso(x, y, folds=2)
    let auto_reg = @moonml.auto_regressor(folds=2).fit(x, y)
    let yc : Array[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
    let auto_clf = @moonml.auto_classifier(folds=2).fit(x, yc)
    println(
      "04-pipeline-and-opt-automl OK: pipe_mse=\{@spec.mse(y, pipe.predict(x))}, tuned_alpha=\{tuned.best_alpha}, best_reg=\{auto_reg.best_name}, best_clf=\{auto_clf.best_name}",
    )
  } catch {
    _ => abort("04-pipeline-and-opt-automl failed")
  }
}
