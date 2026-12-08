---
name: moonml
description: Classical machine learning, trees, GBDT, neighbors, clustering, PCA, and AutoML in MoonBit.
---

# moonml Skill

Use `moonbitstack/moonml` for tabular machine learning without autodiff or deep-learning frameworks.

## Packages

- `@moonml` / `@spec`: `Matrix::from_rows`, `Matrix::from_dataframe`, `StandardScaler`, `Pipeline`, `kfold_split`, `mse`, `mae`, `r2_score`, `accuracy_score`.
- `@linear`: `OLS`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression`, `ShallowMLP`.
- `@tree`: `DecisionTreeRegressor`, `DecisionTreeClassifier`, `RandomForestRegressor`, `ExtraTreesRegressor`.
- `@gbdt`: `GBDT` with `BoostStrategy` (`Exact`, `Histogram`, `SecondOrder`, `Symmetric`).
- `@neighbors`: `KNeighborsRegressor`, `KNeighborsClassifier` backed by `moonvec/index`.
- `@cluster`: `KMeans`, `DBSCAN`, `PCA`, `ca_step_1d`.
- `@automl`: `AutoRegressor`.

## Example

```moonbit
test {
  let x = @moonml.matrix([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]])
  let y : Array[Double] = [5.2, 4.9, 11.1, 10.8]
  let m = @moonml.ridge(alpha=1.0).fit(x, y)
  let p = m.predict(@moonml.matrix([[2.5, 3.5]]))
  assert_true(p[0] > 0.0)
}
```
