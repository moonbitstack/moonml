///|
/// Box-constrained linear regressor solved with `moonopt/nlp` L-BFGS and
/// smooth quadratic box-bound penalties (supports NNLS with `lb = 0.0`).
pub struct BoxConstrainedLinear {
  lb : Double
  ub : Double
  l2 : Double
  max_iter : Int32
  tol : Double
  coef : Array[Double]
  intercept : Double
  fitted : Bool
  status : @optspec.OptStatus
}

///|
/// Creates an unfitted box-constrained regressor with coefficient bounds `[lb, ub]`, L2 penalty `l2`, iteration cap `max_iter` and tolerance `tol`.
pub fn BoxConstrainedLinear::new(
  lb~ : Double = -1.0e9,
  ub~ : Double = 1.0e9,
  l2~ : Double = 0.0,
  max_iter~ : Int32 = 200,
  tol~ : Double = 1.0e-6,
) -> BoxConstrainedLinear raise @spec.Refused {
  if lb > ub {
    raise @spec.Refused::Param("BoxConstrainedLinear: lb must be <= ub")
  }
  if l2 < 0.0 {
    raise @spec.Refused::Param("BoxConstrainedLinear: l2 must be >= 0")
  }
  if max_iter <= 0 {
    raise @spec.Refused::Param("BoxConstrainedLinear: max_iter must be > 0")
  }
  if tol <= 0.0 {
    raise @spec.Refused::Param("BoxConstrainedLinear: tol must be > 0")
  }
  {
    lb,
    ub,
    l2,
    max_iter,
    tol,
    coef: [],
    intercept: 0.0,
    fitted: false,
    status: @optspec.OptStatus::Optimal,
  }
}

///|
pub fn BoxConstrainedLinear::fit(
  self : BoxConstrainedLinear,
  x : @moonvec.NDArray,
  y : Array[Double],
) -> BoxConstrainedLinear raise @spec.Refused {
  let (n, d, flat) = @spec.to_flat_2d(x)
  let n_int = n.to_int()
  let d_int = d.to_int()
  if n_int == 0 || d_int == 0 {
    raise @spec.Refused::Shape("BoxConstrainedLinear::fit: empty X")
  }
  if y.length() != n_int {
    raise @spec.Refused::Shape(
      "BoxConstrainedLinear::fit: X and y row count mismatch",
    )
  }
  let nf = n_int.to_double()
  let lb = self.lb
  let ub = self.ub
  let l2 = self.l2
  let penalty = 1000.0
  let obj = fn(params : Array[Double]) -> Double {
    let b = params[d_int]
    let mut loss = 0.0
    for i = 0; i < n_int; i = i + 1 {
      let mut pred = b
      let row = i * d_int
      for j = 0; j < d_int; j = j + 1 {
        pred = pred + params[j] * flat[row + j]
      }
      let err = pred - y[i]
      loss = loss + err * err
    }
    loss = loss / nf
    for j = 0; j < d_int; j = j + 1 {
      let w = params[j]
      loss = loss + l2 * w * w
      if w < lb {
        let diff = lb - w
        loss = loss + penalty * diff * diff
      } else if w > ub {
        let diff = w - ub
        loss = loss + penalty * diff * diff
      }
    }
    loss
  }
  let grad = fn(params : Array[Double]) -> Array[Double] {
    let g = Array::make(d_int + 1, 0.0)
    let b = params[d_int]
    let inv_n = 2.0 / nf
    for i = 0; i < n_int; i = i + 1 {
      let mut pred = b
      let row = i * d_int
      for j = 0; j < d_int; j = j + 1 {
        pred = pred + params[j] * flat[row + j]
      }
      let err = (pred - y[i]) * inv_n
      g[d_int] = g[d_int] + err
      for j = 0; j < d_int; j = j + 1 {
        g[j] = g[j] + err * flat[row + j]
      }
    }
    for j = 0; j < d_int; j = j + 1 {
      let w = params[j]
      g[j] = g[j] + 2.0 * l2 * w
      if w < lb {
        g[j] = g[j] - 2.0 * penalty * (lb - w)
      } else if w > ub {
        g[j] = g[j] + 2.0 * penalty * (w - ub)
      }
    }
    g
  }
  let init = Array::make(d_int + 1, 0.0)
  for j = 0; j < d_int; j = j + 1 {
    if 0.0 < lb {
      init[j] = lb
    } else if 0.0 > ub {
      init[j] = ub
    }
  }
  let res = @nlp.solve_bfgs(
    obj,
    grad,
    init,
    max_iter=self.max_iter,
    tol=self.tol,
  )
  let coef : Array[Double] = []
  for j = 0; j < d_int; j = j + 1 {
    let mut w = res.x[j]
    if w < lb {
      w = lb
    } else if w > ub {
      w = ub
    }
    coef.push(w)
  }
  {
    lb: self.lb,
    ub: self.ub,
    l2: self.l2,
    max_iter: self.max_iter,
    tol: self.tol,
    coef,
    intercept: res.x[d_int],
    fitted: true,
    status: res.status,
  }
}

///|
pub fn BoxConstrainedLinear::predict(
  self : BoxConstrainedLinear,
  x : @moonvec.NDArray,
) -> Array[Double] raise @spec.Refused {
  if !self.fitted {
    raise @spec.Refused::NotFitted(
      "BoxConstrainedLinear::predict: model not fitted",
    )
  }
  let (n, d, flat) = @spec.to_flat_2d(x)
  let n_int = n.to_int()
  let d_int = d.to_int()
  if d_int != self.coef.length() {
    raise @spec.Refused::Shape(
      "BoxConstrainedLinear::predict: feature count mismatch",
    )
  }
  let out : Array[Double] = []
  for i = 0; i < n_int; i = i + 1 {
    let mut pred = self.intercept
    let row = i * d_int
    for j = 0; j < d_int; j = j + 1 {
      pred = pred + self.coef[j] * flat[row + j]
    }
    out.push(pred)
  }
  out
}

///|
pub impl @spec.Regressor for BoxConstrainedLinear with fn fit(self, x, y) {
  self.fit(x, y)
}

///|
pub impl @spec.Regressor for BoxConstrainedLinear with fn predict(self, x) {
  self.predict(x)
}
