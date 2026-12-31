---
name: moonml
description: Classical machine learning, trees, GBDT, neighbors, clustering, conformal prediction, survival, causal inference and AutoML in MoonBit.
---

# moonml Skill

Use `moonbitstack/moonml` for classical tabular machine learning in MoonBit: linear and kernel models, CART trees, gradient boosting, k-nearest neighbors, clustering, conformal prediction, survival and causal estimators and AutoML. No autodiff or deep-learning runtime is required.

## Packages

- `@moonml`: root facade with `matrix`, `standard_scaler`, `ridge`, `lasso`, `logistic`, `decision_tree`, `gbdt`, `gbdt_classifier`, `knn_regressor`, `knn_classifier`, `kmeans`, `pca`, `auto_regressor` and `auto_classifier`.
- `@spec`: `Refused` error, `matrix_from_rows`, `matrix_from_dataframe`, `Pipeline`, `kfold_split`, `mse`, `mae`, `r2_score`, `accuracy_score`.
- `@preprocess`: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`, `PowerTransformer`, `PolynomialFeatures`, `knn_impute`, `smote`.
- `@linear`: `OLS`, `Ridge`, `Lasso`, `ElasticNet`, `BoxConstrainedLinear`, `LogisticRegression`, `SoftmaxRegression`, `GaussianNB`, `SVC`, `SVR`, `ShallowMLP`.
- `@tree`: `DecisionTreeRegressor`, `DecisionTreeClassifier`, `RandomForestRegressor`, `RandomForestClassifier`, `ExtraTreesRegressor`, `ExtraTreesClassifier`, `IsolationForest`.
- `@gbdt`: `GBDT`, `GBDTClassifier` with `BoostStrategy` (`Exact`, `Histogram`, `SecondOrder`, `Symmetric`).
- `@neighbors`: `KNeighborsRegressor`, `KNeighborsClassifier` backed by `moonvec/index` backends.
- `@cluster`: `KMeans`, `DBSCAN`, `GMM`, `AgglomerativeClustering`, `PCA`, `ca_step_1d`.
- `@conformal`: `SplitConformalRegressor`, `ConformalizedQuantileRegressor`, `AdaptivePredictionSets`.
- `@survival`: `fit_kaplan_meier`, `fit_nelson_aalen`, `fit_cox`, `fit_weibull_aft`, `c_index`, `log_rank`.
- `@causal`: `double_ml_plr`, `t_learner_cate`, `qini_coefficient`.
- `@auto`: `AutoRegressor`, `AutoClassifier`, `tune_ridge_pso`, `tune_ridge_tpe`.
- `@laws`: executable statements checked by the proof pipeline.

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

### Pipeline and AutoML

```moonbit
test {
  let x = @moonml.matrix([
    [1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0],
    [5.0, 6.0], [6.0, 5.0], [7.0, 8.0], [8.0, 7.0],
  ])
  let y : Array[Double] = [5.2, 4.9, 11.1, 10.8, 17.3, 16.9, 23.0, 22.8]
  let pipe = @spec.Pipeline::new(@moonml.standard_scaler(), @moonml.ridge(alpha=1.0)).fit(x, y)
  let preds = pipe.predict(@moonml.matrix([[2.5, 3.5]]))
  assert_eq(preds.length(), 1)
  let auto = @moonml.auto_regressor(folds=3).fit(x, y)
  assert_true(auto.trials.length() > 0)
}
```

## Things to know

- Features are passed as `moonvec.NDArray` matrices built with `@moonml.matrix(rows)` or `@spec.matrix_from_rows(rows)`.
- Classifiers take `Array[Int32]` labels; regressors take `Array[Double]` targets.
- `fit` returns a new fitted model; `predict` and `transform` raise `@spec.Refused` with `Shape`, `NotFitted`, `Param`, `Convergence` or `Data`.
- `KNeighborsRegressor` and `KNeighborsClassifier` accept `backend=@neighbors.IndexBackend::Flat | KdTree | Hnsw | IvfPq`.
- `GBDT::new(strategy=...)` defaults to `BoostStrategy::Exact`.
