<p align="center">
  <img src="docs/assets/logo.svg" width="76" height="76" alt="moonml">
</p>

<h1 align="center">moonml</h1>

<p align="center">Classical machine learning for MoonBit: linear and kernel models, CART trees, gradient boosting, nearest neighbors, clustering, conformal prediction, survival, causal inference, explainability and tabular AutoML &mdash; with no autodiff and no graph runtime.</p>

<p align="center">
  <a href="https://moonbitstack.github.io/moonml/">Homepage</a> &nbsp;&middot;&nbsp;
  <a href="https://moonbitstack.github.io/moonml/guide.html">Guide</a> &nbsp;&middot;&nbsp;
  <a href="https://moonbitstack.github.io/moonml/api.html">API reference</a> &nbsp;&middot;&nbsp;
  <a href="https://moonbitstack.github.io/moonml/playground.html">Playground</a> &nbsp;&middot;&nbsp;
  <a href="https://mooncakes.io/docs/moonbitstack/moonml">mooncakes.io</a>
</p>

---

moonml is a compact library of classical estimators for tabular data. Every model implements the same `Regressor`, `Classifier` or `Transformer` contract from `moonml/spec`, accepts `moonvec.NDArray` feature matrices, and returns one `Refused` error for invalid shapes, bad parameters, unfitted models or failed convergence.

It compiles and runs on `wasm`, `wasm-gc`, `js` and `native`.

## Install

```bash
moon add moonbitstack/moonml
```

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

## Packages

| Package | Role |
| :-- | :-- |
| `moonml` | Root facade re-exporting the core estimators and constructors |
| `moonml/spec` | `Refused` error, 2-D `NDArray` helpers, estimator traits, pipelines and recipes, metrics, drift detectors, XAI and verification |
| `moonml/preprocess` | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler`, `PowerTransformer`, `knn_impute`, `smote`, `OrderedTargetStats` and `PolynomialFeatures` |
| `moonml/linear` | `OLS`, `Ridge`, `Lasso`, `ElasticNet`, `BoxConstrainedLinear`, `IsotonicRegression`, `QuantileRegressor`, `TweedieRegressor`, `GaussianProcessRegressor`, `LogisticRegression`, `SoftmaxRegression`, `GaussianNB`, `SVC`, `SVR` and `ShallowMLP` |
| `moonml/tree` | `SplitCriterion`, `DecisionTreeRegressor`, `DecisionTreeClassifier`, `RandomForestRegressor`, `RandomForestClassifier`, `ExtraTreesRegressor`, `ExtraTreesClassifier`, `IsolationForest` and stacking helpers |
| `moonml/gbdt` | `GBDT` regressor and `GBDTClassifier` with `Exact`, `Histogram`, `SecondOrder` and `Symmetric` strategies, GOSS sampling, histogram utilities and feature contributions |
| `moonml/neighbors` | `KNeighborsRegressor`, `KNeighborsClassifier`, `KnnGraph`, `local_outlier_factor` and `KernelDensity` over `moonvec/index` backends (`Flat`, `KdTree`, `Hnsw`, `IvfPq`) |
| `moonml/cluster` | `KMeans`, `DBSCAN`, `GMM`, `AgglomerativeClustering`, `silhouette_score`, `PCA`, `nmf_fit_transform`, `spectral_clustering` and `ca_step_1d` / `ca_step_2d` |
| `moonml/conformal` | `SplitConformalRegressor`, `ConformalizedQuantileRegressor`, `AdaptivePredictionSets`, `AdaptiveConformalInference` and `empirical_coverage` |
| `moonml/survival` | `fit_kaplan_meier`, `fit_nelson_aalen`, `fit_cox`, `fit_weibull_aft`, `c_index`, `ibs_score` and `log_rank` |
| `moonml/causal` | `double_ml_plr`, `t_learner_cate`, `qini_coefficient`, `qini_curve` and `auuc_score` |
| `moonml/auto` | `AutoRegressor`, `AutoClassifier`, `MetaFeatures`, `caruana_ensemble_weights`, `tune_ridge_pso` and `tune_ridge_tpe` |
| `moonml/laws` | Executable algebraic laws for k-fold bounds, ridge positivity, partitions and tree depth |

## Quick tour

```moonbit
test {
  let x = @moonml.matrix([
    [1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0],
    [5.0, 6.0], [6.0, 5.0], [7.0, 8.0], [8.0, 7.0],
  ])
  let y : Array[Double] = [5.2, 4.9, 11.1, 10.8, 17.3, 16.9, 23.0, 22.8]
  let xq = @moonml.matrix([[2.5, 3.5], [7.5, 6.5]])

  // Linear family and pipelines
  let ridge = @moonml.ridge(alpha=1.0).fit(x, y)
  assert_true(@spec.r2_score(y, ridge.predict(x)) > 0.99)
  let pipe = @spec.Pipeline::new(@moonml.standard_scaler(), @moonml.ridge(alpha=1.0)).fit(x, y)
  assert_true(pipe.predict(xq).length() == 2)

  // Trees, boosting and neighbors
  let gbdt = @gbdt.GBDT::new(strategy=@gbdt.BoostStrategy::Histogram).fit(x, y)
  assert_true(gbdt.predict(xq).length() == 2)
  let knn = @neighbors.KNeighborsRegressor::new(k=3, backend=@neighbors.IndexBackend::KdTree).fit(x, y)
  assert_true(knn.predict(xq).length() == 2)

  // Clustering and PCA
  let clusters = @moonml.kmeans(k=2).fit(x)
  assert_true(clusters.inertia > 0.0)
  let pca = @moonml.pca(n_components=1).fit(x)
  assert_true(pca.transform(x).shape() == [8, 1])

  // AutoML selection
  let auto = @moonml.auto_regressor(folds=3).fit(x, y)
  assert_true(auto.trials.length() > 0)
}
```

## Examples

| Example | What it shows |
| :-- | :-- |
| `src/examples/01-ml-tour` | Ridge regression, `r2_score`, and `AutoRegressor` on a small regression table |
| `src/examples/02-classification-bench` | `SVC` (RBF kernel), `GaussianNB`, `RandomForestClassifier`, `GBDTClassifier` (`SecondOrder`), and `precision_recall_f1` |
| `src/examples/03-clustering-and-pca` | `GMM` (BIC), `AgglomerativeClustering` (Ward linkage), `silhouette_score`, and `PCA` `inverse_transform` |
| `src/examples/04-pipeline-and-opt-automl` | `Pipeline` (`MinMaxScaler` + `Ridge`), hyperparameter search (`tune_ridge_cfo`), and DAG-scheduled `AutoRegressor` / `AutoClassifier` |
| `src/examples/browser` | Foreign-library glue compiled to JavaScript for the interactive decision-surface playground on the site |

Run the native examples from the repository root:

```bash
moon run src/examples/01-ml-tour --target native
moon run src/examples/02-classification-bench --target native
moon run src/examples/03-clustering-and-pca --target native
moon run src/examples/04-pipeline-and-opt-automl --target native
```

## Consistency

Numerical parity is checked in `src/ml_test.mbt` and `src/diff_sklearn_test.mbt` against `scikit-learn 1.8` reference outputs:

| Family | Estimators / metrics | Parity tolerance |
| :-- | :-- | :-- |
| Preprocessing | `StandardScaler`, `MinMaxScaler`, `RobustScaler` (`transform` & `inverse_transform`), `PolynomialFeatures` | `<= 1e-9` (`1e-12` for polynomial expansion) |
| Linear & kernel | `OLS`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression`, `SoftmaxRegression`, `SVC`, `SVR`, `GaussianNB` | `<= 1e-6` (`1e-5` Lasso, `1e-4` Logistic proba, `1e-9` GaussianNB) |
| Trees & GBDT | `DecisionTree`, `RandomForest`, `ExtraTrees`, `GBDT` (`Exact`, `Histogram`, `SecondOrder`, `Symmetric`) | `R² > 0.85–0.99` on benchmark fixtures |
| Clustering & PCA | `KMeans`, `DBSCAN`, `GMM`, `AgglomerativeClustering`, `PCA` (`inverse_transform`), `silhouette_score` | `<= 1e-6` (`PCA`), `<= 1e-9` (`silhouette_score`) |
| Metrics & CV | `confusion_matrix`, `precision_recall_f1`, `roc_auc_score`, `log_loss`, `StratifiedKFold` | `<= 1e-12` (`1e-9` `log_loss`), exact matrix counts |

## Machine-checked laws

`moonml/laws` defines **21** formal theorems discharged by Z3 via `moon prove src/laws`:

- Partitioning & CV: `train_test_partition_exact`, `kfold_bounds_valid`, `stratified_fold_nonempty`, `confusion_matrix_sum_exact`
- Model bounds: `tree_depth_bounded`, `ridge_alpha_strictly_positive`, `minmax_clip_bounds`, `class_index_valid`, `knn_k_bounded`, `law_knn_k_valid`
- Boosting & trees: `law_hist_subtraction_conserved`, `law_monotone_leaf_bounds_disjoint`, `law_oblivious_bitmask_in_bounds`, `law_cat_split_nonempty`, `law_tree_shap_interaction_idx`
- Conformal, fairness & tuning: `law_conformal_quantile_idx`, `law_mondrian_quantile_idx`, `law_cv_plus_rank_bounded`, `law_halving_budget_bounded`, `law_fairness_diff_bounded`, `law_knob_merge_idempotent`

In addition, `scripts/verify_formal.py` verifies **12** continuous optimality & KKT proofs:

- **6 Z3 proofs**: Lasso soft-thresholding KKT optimality, Ridge Hessian strict positive definiteness, KMeans squared-distance non-negativity & zero-iff-equal, `R² <= 1.0` upper bound, RBF kernel distance symmetry & non-negativity, binary hinge loss non-negativity & margin saturation.
- **6 SymPy proofs**: Ridge closed-form stationary point, logistic sigmoid derivative & symmetry, logistic NLL gradient & Hessian, CART SSE split gain non-negative identity, softmax log-sum-exp shift invariance, Gaussian NB posterior normalization.

## Conformance

CI (`.github/workflows/ci.yml`) runs across `ubuntu-26.04`, `macos-26`, and `windows-2025`:

- `moon check --target all --deny-warn`, `moon build --target all`, and `moon test --target all` (**80/80** passing on each of `wasm`, `wasm-gc`, `js`, and `native`)
- `moon prove src/laws` with Z3 (Linux) and `scripts/verify_formal.py` (6 Z3 + 6 SymPy continuous proofs)
- Native execution of `src/examples/01-*` through `04-*`, JS build of `src/examples/browser`
- `moon fmt` cleanliness, `moon info --target all` interface sync, `agentskills validate` on `docs/skills/*`
- `scripts/check_snippets.py`, `scripts/gen_api.py && git diff --exit-code docs/api.html`, and `scripts/check_site.py`

## License

Apache-2.0.
