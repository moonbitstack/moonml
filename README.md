# moonml

Classical machine learning, decision trees, gradient boosting, nearest neighbors, clustering, dimensionality reduction, and AutoML for MoonBit (`wasm`, `wasm-gc`, `js`, and `native`).

## Installation

```bash
moon add moonbitstack/moonml
```

## Subpackages

| Package | Role |
| :---: | :---: |
| `moonbitstack/moonml` | Root facade re-exporting core ML estimators |
| `moonbitstack/moonml/spec` | `Refused` errors, `moonvec.NDArray` 2D helpers, `Regressor`/`Classifier`/`Transformer`, `Pipeline`, `kfold_split`, and metrics |
| `moonbitstack/moonml/preprocess` | `StandardScaler` (`fit`/`transform`/`fit_transform`) over `moonvec.NDArray` |
| `moonbitstack/moonml/linear` | `OLS`, `Ridge`, `Lasso`, `ElasticNet`, `LogisticRegression`, and `ShallowMLP` |
| `moonbitstack/moonml/tree` | `DecisionTreeRegressor`, `DecisionTreeClassifier`, `RandomForestRegressor`, and `ExtraTreesRegressor` |
| `moonbitstack/moonml/gbdt` | Unified `GBDT` with `Exact`, `Histogram`, `SecondOrder`, and `Symmetric` strategies |
| `moonbitstack/moonml/neighbors` | `KNeighborsRegressor` and `KNeighborsClassifier` backed by `moonvec/index` |
| `moonbitstack/moonml/cluster` | `KMeans`, `DBSCAN`, `PCA`, and 1D cellular automaton `ca_step_1d` |
| `moonbitstack/moonml/automl` | `AutoRegressor` with `@moondask.Graph` DAG orchestration and K-fold CV |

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

`src/laws` is verified by `moon prove src/laws`, and `scripts/verify_formal.py` verifies Lasso KKT optimality, Ridge positive-definiteness, logistic NLL gradient/Hessian, and CART SSE split identities in Z3 and SymPy.
