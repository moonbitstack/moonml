///|
fn main {
  try {
    let x = @moonml.matrix([
      [0.0, 0.0, 1.0],
      [0.2, 0.1, 1.1],
      [0.1, -0.1, 0.9],
      [5.0, 5.0, 2.0],
      [5.2, 4.9, 2.1],
      [4.9, 5.1, 1.9],
    ])
    let g = @moonml.gmm(n_components=2).fit(x)
    let agg = @moonml.agglomerative(
      n_clusters=2,
      linkage=@cluster.Linkage::Ward,
    ).fit_predict(x)
    let sil = @cluster.silhouette_score(x, agg)
    let pca = @moonml.pca(n_components=2).fit(x)
    let z = pca.transform(x)
    let rec = pca.inverse_transform(z)
    println(
      "03-clustering-and-pca OK: gmm_bic=\{g.bic()}, sil=\{sil}, rec_rows=\{rec.shape()[0]}",
    )
  } catch {
    _ => abort("03-clustering-and-pca failed")
  }
}
