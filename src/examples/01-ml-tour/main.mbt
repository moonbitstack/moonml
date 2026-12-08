///|
fn main {
  try {
    let x = @moonml.matrix([
      [1.0, 2.0],
      [2.0, 1.0],
      [3.0, 4.0],
      [4.0, 3.0],
      [5.0, 6.0],
      [6.0, 5.0],
      [7.0, 8.0],
      [8.0, 7.0],
    ])
    let y : Array[Double] = [5.2, 4.9, 11.1, 10.8, 17.3, 16.9, 23.0, 22.8]
    let model = @moonml.ridge(alpha=1.0).fit(x, y)
    let pred = model.predict(@moonml.matrix([[2.5, 3.5], [7.5, 6.5]]))
    let r2 = @spec.r2_score(y, model.predict(x))
    println("Ridge pred=[\{pred[0]}, \{pred[1]}], train R2=\{r2}")

    let auto = @moonml.auto_regressor(folds=3).fit(x, y)
    println("AutoRegressor best=\{auto.best_name}, cv_mse=\{auto.best_cv_mse}")
  } catch {
    _ => println("error running ml tour")
  }
}
