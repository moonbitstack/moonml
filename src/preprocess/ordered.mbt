///|
/// Online permutation-ordered target statistics preventing target leakage (shared with `gbdt` & `moonft`).
pub struct OrderedTargetStats {
  prior : Double
  smoothing : Double
  sums : Map[Int32, Double]
  counts : Map[Int32, Int32]
}

///|
/// Create an `OrderedTargetStats` accumulator.
pub fn OrderedTargetStats::new(
  prior~ : Double,
  smoothing~ : Double = 10.0,
) -> OrderedTargetStats {
  { prior, smoothing, sums: Map([]), counts: Map([]), }
}

///|
/// Compute leak-free ordered target encoding sequentially over `(categories, targets)`.
pub fn OrderedTargetStats::fit_transform_ordered(
  self : OrderedTargetStats,
  cats : ArrayView[Int32],
  targets : ArrayView[Double],
) -> Array[Double] raise @spec.Refused {
  let n = cats.length()
  if targets.length() != n {
    raise @spec.Shape("cats and targets lengths must match")
  }
  let out = Array::make(n, self.prior)
  for i = 0; i < n; i = i + 1 {
    let c = cats[i]
    let s = self.sums.get(c).unwrap_or(0.0)
    let cnt = self.counts.get(c).unwrap_or(0)
    out[i] = (s + self.smoothing * self.prior) /
      (cnt.to_double() + self.smoothing)
    self.sums[c] = s + targets[i]
    self.counts[c] = cnt + 1
  }
  out
}
