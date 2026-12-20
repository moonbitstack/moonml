# moonml

Classical machine learning, kernel SVM, decision trees, gradient boosting, nearest neighbors, clustering, conformal prediction, survival analysis, causal inference, explainability, and AutoML for MoonBit (`wasm`, `wasm-gc`, `js`, and `native`).

## Installation

```bash
moon add moonbitstack/moonml
```

## Subpackages

| Package | Role |
| :---: | :--- |
| `moonbitstack/moonml` | Root facade re-exporting core ML estimators and constructors |
| `moonbitstack/moonml/spec` | `Refused` errors, `moonvec.NDArray` 2D helpers, `Regressor`/`Classifier`/`Transformer`/`AotCompilable`, `Pipeline`/`ClassifierPipeline`, `Recipe`/`FittedRecipe` (`@moondata/pipe.FrameTransform`), delegated splits (`@moondata/split`) and metrics (`@moonstat/metrics`), drift detectors (`Adwin`, `PageHinkley`), XAI (`linear_shap`, `permutation_importance`, `find_counterfactual_linear`), and verification (`verify_linear_robustness`, `verify_monotone_1d`) |
| `moonbitstack/moonml/preprocess` | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`, `PowerTransformer`, `OrderedTargetStats`, `knn_impute`, `smote`, and `PolynomialFeatures` |
| `moonbitstack/moonml/linear` | `OLS`, `Ridge`, `Lasso`, `ElasticNet`, `BoxConstrainedLinear` (`moonopt/nlp`), `IsotonicRegression`, `QuantileRegressor`, `TweedieRegressor`, `GaussianProcessRegressor` (`moonopt/bo`), `label_spreading`, `LogisticRegression`, `SoftmaxRegression`, `GaussianNB`, `SVC`, `SVR` (`Linear`/`Poly`/`Rbf`/`Sigmoid` kernels), and `ShallowMLP` |
| `moonbitstack/moonml/tree` | `SplitCriterion` (`Gini`/`Entropy`), `DecisionTreeRegressor`, `DecisionTreeClassifier`, `RandomForestRegressor` (`@moonopt/bo.Surrogate`), `ExtraTreesRegressor`, `RandomForestClassifier`, `ExtraTreesClassifier`, `IsolationForest`, and `oof_stack_mean` |
| `moonbitstack/moonml/gbdt` | Unified `GBDT` regressor and `GBDTClassifier` with `Exact`, `Histogram`, `SecondOrder`, and `Symmetric` strategies, optional GOSS sampling, `HistBin`/`subtract_histogram`, `l1_l2_leaf_weight`, `predict_contrib`, and `apply_leaves` |
| `moonbitstack/moonml/neighbors` | `KNeighborsRegressor`, `KNeighborsClassifier` (`predict`/`predict_proba`), `KnnGraph`/`knn_graph`, `local_outlier_factor`, and `KernelDensity` backed by `moonvec/index` (`Flat`/`KdTree`/`Hnsw`/`IvfPq`) |
| `moonbitstack/moonml/cluster` | `KMeans`, `DBSCAN`, `GMM` (EM, `predict_proba`, `bic`/`aic`), `AgglomerativeClustering` (`Single`/`Complete`/`Average`/`Ward`), `silhouette_score`, `PCA` (`transform`/`inverse_transform`), `nmf_fit_transform`, `spectral_clustering`, and `ca_step_1d`/`ca_step_2d` |
| `moonbitstack/moonml/conformal` | Distribution-free prediction sets and intervals: `SplitConformalRegressor`, `ConformalizedQuantileRegressor`, `AdaptivePredictionSets`, `AdaptiveConformalInference`, and `empirical_coverage` |
| `moonbitstack/moonml/survival` | Survival analysis delegating to `@moonstat`: `fit_kaplan_meier`, `fit_nelson_aalen`, `fit_cox`, `fit_weibull_aft`, `c_index`, and `log_rank` |
| `moonbitstack/moonml/causal` | Causal inference estimators: `double_ml_plr`, `t_learner_cate`, and `qini_coefficient` |
| `moonbitstack/moonml/auto` | `AutoRegressor` and `AutoClassifier` with `@moondask.Graph` DAG CV orchestration, `MetaFeatures`/`extract_meta_features`, `caruana_ensemble_weights`, `tune_ridge_pso`, and `tune_ridge_tpe` (`moonopt/bo`) |

## Quick Start

```moonbit
test {
  let x = @moonml.matrix([
    [1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0],
  ])
  let y : Array[Double] = [5.2, 4.9, 11.1, 10.8]
  let model = @moonml.ridge(alpha=1.0).fit(x, y)
  let pred = model.predict(@moonml.matrix([[2.5, 3.5]]))
  assert_true(pred.length() == 1)
}
```

## Conformance

- Automated verification runs on `ubuntu-26.04`, `macos-26`, and `windows-2025` for `wasm`, `wasm-gc`, `js`, and `native` (52 tests across all 4 targets), with `src/laws` formally proved by `moon prove src/laws`, `scripts/verify_formal.py` proving 6 Z3 and 6 SymPy theorems (Lasso KKT, Ridge PD, KMeans, R2, RBF symmetry, Hinge loss, Softmax shift invariance, Gaussian NB normalization), and differential checks against `scikit-learn 1.8.0`.
