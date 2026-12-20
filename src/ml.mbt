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

///|
pub fn minmax_scaler(
  min_val~ : Double = 0.0,
  max_val~ : Double = 1.0,
) -> @preprocess.MinMaxScaler raise @spec.Refused {
  @preprocess.MinMaxScaler::new(min_val~, max_val~)
}

///|
pub fn robust_scaler() -> @preprocess.RobustScaler {
  @preprocess.RobustScaler::new()
}

///|
pub fn poly_features(
  degree~ : Int32 = 2,
  include_bias~ : Bool = false,
) -> @preprocess.PolynomialFeatures raise @spec.Refused {
  @preprocess.PolynomialFeatures::new(degree~, include_bias~)
}

///|
pub fn svc(
  c~ : Double = 1.0,
  kernel~ : @linear.Kernel = @linear.Kernel::Rbf(0.5),
) -> @linear.SVC raise @spec.Refused {
  @linear.SVC::new(c~, kernel~)
}

///|
pub fn svr(
  c~ : Double = 1.0,
  eps~ : Double = 0.1,
  kernel~ : @linear.Kernel = @linear.Kernel::Rbf(0.5),
) -> @linear.SVR raise @spec.Refused {
  @linear.SVR::new(c~, eps~, kernel~)
}

///|
pub fn softmax_regression(
  l2~ : Double = 0.1,
) -> @linear.SoftmaxRegression raise @spec.Refused {
  @linear.SoftmaxRegression::new(l2~)
}

///|
pub fn gaussian_nb(var_smoothing~ : Double = 1.0e-9) -> @linear.GaussianNB {
  @linear.GaussianNB::new(var_smoothing~)
}

///|
pub fn random_forest_classifier(
  n_estimators~ : Int32 = 15,
  max_depth~ : Int32 = 6,
) -> @tree.RandomForestClassifier raise @spec.Refused {
  @tree.RandomForestClassifier::new(n_estimators~, max_depth~)
}

///|
pub fn extra_trees_classifier(
  n_estimators~ : Int32 = 15,
  max_depth~ : Int32 = 6,
) -> @tree.ExtraTreesClassifier raise @spec.Refused {
  @tree.ExtraTreesClassifier::new(n_estimators~, max_depth~)
}

///|
pub fn gbdt_classifier(
  n_estimators~ : Int32 = 20,
  learning_rate~ : Double = 0.2,
  max_depth~ : Int32 = 2,
) -> @gbdt.GBDTClassifier raise @spec.Refused {
  @gbdt.GBDTClassifier::new(n_estimators~, learning_rate~, max_depth~)
}

///|
pub fn knn_classifier(
  k~ : Int32 = 3,
) -> @neighbors.KNeighborsClassifier raise @spec.Refused {
  @neighbors.KNeighborsClassifier::new(k~)
}

///|
pub fn gmm(n_components~ : Int32 = 2) -> @cluster.GMM raise @spec.Refused {
  @cluster.GMM::new(n_components~)
}

///|
pub fn agglomerative(
  n_clusters~ : Int32 = 2,
  linkage~ : @cluster.Linkage = @cluster.Linkage::Average,
) -> @cluster.AgglomerativeClustering raise @spec.Refused {
  @cluster.AgglomerativeClustering::new(n_clusters~, linkage~)
}

///|
pub fn auto_classifier(
  folds~ : Int32 = 3,
) -> @automl.AutoClassifier raise @spec.Refused {
  @automl.AutoClassifier::new(folds~)
}
