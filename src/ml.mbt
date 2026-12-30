///|
pub using @spec {trait Online, trait Clusterer, trait Outlier}

///|
/// Builds a 2-D `NDArray` feature matrix from equal-length rows. Raises `Refused::Shape` when rows are empty or ragged.
pub fn matrix(
  rows : Array[Array[Double]],
) -> @moonvec.NDArray raise @spec.Refused {
  @spec.matrix_from_rows(rows)
}

///|
/// Creates an unfitted `StandardScaler`.
pub fn standard_scaler() -> @preprocess.StandardScaler {
  @preprocess.StandardScaler::new()
}

///|
/// Creates a `Ridge` regression estimator with L2 penalty `alpha` (default `1.0`). Raises `Refused::Param` when `alpha < 0`.
pub fn ridge(alpha~ : Double = 1.0) -> @linear.Ridge raise @spec.Refused {
  @linear.Ridge::new(alpha~)
}

///|
/// Creates a `Lasso` regression estimator with L1 penalty `alpha` (default `1.0`).
pub fn lasso(alpha~ : Double = 1.0) -> @linear.Lasso raise @spec.Refused {
  @linear.Lasso::new(alpha~)
}

///|
/// Creates a binary `LogisticRegression` classifier with inverse regularisation strength `c` (default `1.0`).
pub fn logistic(
  c~ : Double = 1.0,
) -> @linear.LogisticRegression raise @spec.Refused {
  @linear.LogisticRegression::new(c~)
}

///|
/// Creates a CART `DecisionTreeRegressor` with `max_depth` (default `6`).
pub fn decision_tree(
  max_depth~ : Int32 = 6,
) -> @tree.DecisionTreeRegressor raise @spec.Refused {
  @tree.DecisionTreeRegressor::new(max_depth~)
}

///|
/// Creates a gradient-boosted regression tree ensemble with the given tree count, learning rate and depth.
pub fn gbdt(
  n_estimators~ : Int32 = 20,
  learning_rate~ : Double = 0.1,
  max_depth~ : Int32 = 2,
) -> @gbdt.GBDT raise @spec.Refused {
  @gbdt.GBDT::new(n_estimators~, learning_rate~, max_depth~)
}

///|
/// Creates a `KNeighborsRegressor` using `k` nearest neighbours (default `3`).
pub fn knn_regressor(
  k~ : Int32 = 3,
) -> @neighbors.KNeighborsRegressor raise @spec.Refused {
  @neighbors.KNeighborsRegressor::new(k~)
}

///|
/// Creates a `KMeans` clusterer with `k` clusters (default `2`).
pub fn kmeans(k~ : Int32 = 2) -> @cluster.KMeans raise @spec.Refused {
  @cluster.KMeans::new(k~)
}

///|
/// Creates a `PCA` transformer keeping `n_components` principal axes (default `2`).
pub fn pca(n_components~ : Int32 = 2) -> @cluster.PCA raise @spec.Refused {
  @cluster.PCA::new(n_components~)
}

///|
/// Creates an `AutoRegressor` comparing candidate regressors over k-fold cross-validation.
pub fn auto_regressor(
  folds~ : Int32 = 3,
) -> @auto.AutoRegressor raise @spec.Refused {
  @auto.AutoRegressor::new(folds~)
}

///|
/// Creates a `MinMaxScaler` mapping features into `[min_val, max_val]`.
pub fn minmax_scaler(
  min_val~ : Double = 0.0,
  max_val~ : Double = 1.0,
) -> @preprocess.MinMaxScaler raise @spec.Refused {
  @preprocess.MinMaxScaler::new(min_val~, max_val~)
}

///|
/// Creates a `RobustScaler` using the median and interquartile range.
pub fn robust_scaler() -> @preprocess.RobustScaler {
  @preprocess.RobustScaler::new()
}

///|
/// Creates a `PolynomialFeatures` transformer of degree `degree` with optional bias column.
pub fn poly_features(
  degree~ : Int32 = 2,
  include_bias~ : Bool = false,
) -> @preprocess.PolynomialFeatures raise @spec.Refused {
  @preprocess.PolynomialFeatures::new(degree~, include_bias~)
}

///|
/// Creates a kernel `SVC` classifier with penalty `c` and `kernel`.
pub fn svc(
  c~ : Double = 1.0,
  kernel~ : @linear.Kernel = @linear.Kernel::Rbf(0.5),
) -> @linear.SVC raise @spec.Refused {
  @linear.SVC::new(c~, kernel~)
}

///|
/// Creates a kernel `SVR` regressor with penalty `c`, epsilon tube `eps` and `kernel`.
pub fn svr(
  c~ : Double = 1.0,
  eps~ : Double = 0.1,
  kernel~ : @linear.Kernel = @linear.Kernel::Rbf(0.5),
) -> @linear.SVR raise @spec.Refused {
  @linear.SVR::new(c~, eps~, kernel~)
}

///|
/// Creates a multinomial `SoftmaxRegression` classifier with L2 penalty `l2`.
pub fn softmax_regression(
  l2~ : Double = 0.1,
) -> @linear.SoftmaxRegression raise @spec.Refused {
  @linear.SoftmaxRegression::new(l2~)
}

///|
/// Creates a `GaussianNB` classifier with variance smoothing `var_smoothing`.
pub fn gaussian_nb(var_smoothing~ : Double = 1.0e-9) -> @linear.GaussianNB {
  @linear.GaussianNB::new(var_smoothing~)
}

///|
/// Creates a `RandomForestClassifier` ensemble with `n_estimators` trees and maximum depth `max_depth`.
pub fn random_forest_classifier(
  n_estimators~ : Int32 = 15,
  max_depth~ : Int32 = 6,
) -> @tree.RandomForestClassifier raise @spec.Refused {
  @tree.RandomForestClassifier::new(n_estimators~, max_depth~)
}

///|
/// Creates an `ExtraTreesClassifier` ensemble with `n_estimators` trees and maximum depth `max_depth`.
pub fn extra_trees_classifier(
  n_estimators~ : Int32 = 15,
  max_depth~ : Int32 = 6,
) -> @tree.ExtraTreesClassifier raise @spec.Refused {
  @tree.ExtraTreesClassifier::new(n_estimators~, max_depth~)
}

///|
/// Creates a gradient-boosted classification tree ensemble with the given tree count, learning rate and depth.
pub fn gbdt_classifier(
  n_estimators~ : Int32 = 20,
  learning_rate~ : Double = 0.2,
  max_depth~ : Int32 = 2,
) -> @gbdt.GBDTClassifier raise @spec.Refused {
  @gbdt.GBDTClassifier::new(n_estimators~, learning_rate~, max_depth~)
}

///|
/// Creates a `KNeighborsClassifier` using `k` nearest neighbours (default `3`).
pub fn knn_classifier(
  k~ : Int32 = 3,
) -> @neighbors.KNeighborsClassifier raise @spec.Refused {
  @neighbors.KNeighborsClassifier::new(k~)
}

///|
/// Creates a Gaussian mixture model with `n_components` components.
pub fn gmm(n_components~ : Int32 = 2) -> @cluster.GMM raise @spec.Refused {
  @cluster.GMM::new(n_components~)
}

///|
/// Creates an `AgglomerativeClustering` model with `n_clusters` clusters and linkage criterion `linkage`.
pub fn agglomerative(
  n_clusters~ : Int32 = 2,
  linkage~ : @cluster.Linkage = @cluster.Linkage::Average,
) -> @cluster.AgglomerativeClustering raise @spec.Refused {
  @cluster.AgglomerativeClustering::new(n_clusters~, linkage~)
}

///|
/// Creates an `AutoClassifier` comparing candidate classifiers over k-fold cross-validation.
pub fn auto_classifier(
  folds~ : Int32 = 3,
) -> @auto.AutoClassifier raise @spec.Refused {
  @auto.AutoClassifier::new(folds~)
}
