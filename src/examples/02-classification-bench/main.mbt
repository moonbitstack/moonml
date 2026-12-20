///|
fn main {
  try {
    let x = @moonml.matrix([
      [0.0, 0.0],
      [0.2, 0.1],
      [0.1, 0.3],
      [0.4, 0.2],
      [4.0, 4.0],
      [4.2, 3.9],
      [3.9, 4.2],
      [4.4, 4.1],
    ])
    let y : Array[Int32] = [0, 0, 0, 0, 1, 1, 1, 1]
    let svc = @moonml.svc(c=5.0, kernel=@linear.Kernel::Rbf(0.5)).fit(x, y)
    let gnb = @moonml.gaussian_nb().fit(x, y)
    let rf = @moonml.random_forest_classifier(n_estimators=10, max_depth=3).fit(
      x, y,
    )
    let gbdt = @gbdt.GBDTClassifier::new(
      n_estimators=10,
      strategy=@gbdt.BoostStrategy::SecondOrder,
    ).fit(x, y)
    let (p, r, f1) = @spec.precision_recall_f1(y, svc.predict(x))
    println(
      "02-classification-bench OK: svc_f1=\{f1}, p=\{p}, r=\{r}, gnb_acc=\{@spec.accuracy_score(y, gnb.predict(x))}, rf_acc=\{@spec.accuracy_score(y, rf.predict(x))}, gbdt_acc=\{@spec.accuracy_score(y, gbdt.predict(x))}",
    )
  } catch {
    _ => abort("02-classification-bench failed")
  }
}
