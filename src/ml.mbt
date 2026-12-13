///|
pub fn matrix(
  rows : Array[Array[Double]],
) -> @moonvec.NDArray raise @spec.Refused {
  @spec.matrix_from_rows(rows)
}

///|
pub fn standard_scaler() -> @preprocess.StandardScaler {
  @preprocess.StandardScaler::new()
}

///|
pub fn ridge(alpha~ : Double = 1.0) -> @linear.Ridge raise @spec.Refused {
  @linear.Ridge::new(alpha~)
}

///|
pub fn lasso(alpha~ : Double = 1.0) -> @linear.Lasso raise @spec.Refused {
  @linear.Lasso::new(alpha~)
}

///|
pub fn logistic(
  c~ : Double = 1.0,
) -> @linear.LogisticRegression raise @spec.Refused {
  @linear.LogisticRegression::new(c~)
}

///|
pub fn decision_tree(
  max_depth~ : Int32 = 6,
) -> @tree.DecisionTreeRegressor raise @spec.Refused {
  @tree.DecisionTreeRegressor::new(max_depth~)
}

///|
pub fn gbdt(
  n_estimators~ : Int32 = 20,
  learning_rate~ : Double = 0.1,
  max_depth~ : Int32 = 2,
) -> @gbdt.GBDT raise @spec.Refused {
  @gbdt.GBDT::new(n_estimators~, learning_rate~, max_depth~)
}

///|
pub fn knn_regressor(
  k~ : Int32 = 3,
) -> @neighbors.KNeighborsRegressor raise @spec.Refused {
  @neighbors.KNeighborsRegressor::new(k~)
}

///|
pub fn kmeans(k~ : Int32 = 2) -> @cluster.KMeans raise @spec.Refused {
  @cluster.KMeans::new(k~)
}

///|
pub fn pca(n_components~ : Int32 = 2) -> @cluster.PCA raise @spec.Refused {
  @cluster.PCA::new(n_components~)
}

///|
pub fn auto_regressor(
  folds~ : Int32 = 3,
) -> @automl.AutoRegressor raise @spec.Refused {
  @automl.AutoRegressor::new(folds~)
}
