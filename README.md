# moonml

Classical machine learning, kernel SVM, decision trees, gradient boosting, nearest neighbors, clustering, dimensionality reduction, metrics, and AutoML for MoonBit (`wasm`, `wasm-gc`, `js`, and `native`).

## Installation

```bash
moon add moonbitstack/moonml
```

## Subpackages

| Package | Role |
| :---: | :--- |
| `moonbitstack/moonml` | Root facade re-exporting core ML estimators and constructors |
| `moonbitstack/moonml/spec` | `Refused` errors, `moonvec.NDArray` 2D helpers, `Regressor`/`Classifier`/`Transformer`, `Pipeline`/`ClassifierPipeline`, `train_test_split_idx`, `kfold_split`, `stratified_kfold_split`, `mse`/`mae`/`r2_score`/`accuracy_score`/`confusion_matrix`/`precision_recall_f1`/`log_loss`/`roc_auc_score` |
| `moonbitstack/moonml/preprocess` | `StandardScaler`, `MinMaxScaler`, `RobustScaler` (`fit`/`transform`/`inverse_transform`), and `PolynomialFeatures` |
| `moonbitstack/moonml/linear` | `OLS`, `Ridge`, `Lasso`, `ElasticNet`, `BoxConstrainedLinear` (`moonopt/nlp`), `LogisticRegression`, `SoftmaxRegression`, `GaussianNB`, `SVC`, `SVR` (`Linear`/`Poly`/`Rbf`/`Sigmoid` kernels), and `ShallowMLP` |
| `moonbitstack/moonml/tree` | `SplitCriterion` (`Gini`/`Entropy`), `DecisionTreeRegressor`, `DecisionTreeClassifier`, `RandomForestRegressor`, `ExtraTreesRegressor`, `RandomForestClassifier`, `ExtraTreesClassifier` |
| `moonbitstack/moonml/gbdt` | Unified `GBDT` regressor and `GBDTClassifier` with `Exact`, `Histogram`, `SecondOrder`, and `Symmetric` strategies plus optional GOSS sampling |
| `moonbitstack/moonml/neighbors` | `KNeighborsRegressor` and `KNeighborsClassifier` (`predict`/`predict_proba`) backed by `moonvec/index` (`Flat`/`KdTree`/`Hnsw`/`IvfPq`) |
| `moonbitstack/moonml/cluster` | `KMeans`, `DBSCAN`, `GMM` (EM, `predict_proba`, `bic`/`aic`), `AgglomerativeClustering` (`Single`/`Complete`/`Average`/`Ward`), `silhouette_score`, `PCA` (`transform`/`inverse_transform`), and `ca_step_1d` |
| `moonbitstack/moonml/automl` | `AutoRegressor` and `AutoClassifier` with `@moondask.Graph` DAG CV orchestration and `tune_ridge_pso` (`moonopt/bo`) |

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
