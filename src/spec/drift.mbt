///|
/// Adaptive windowing (ADWIN-style) online concept drift detector.
pub struct Adwin {
  delta : Double
  window : Array[Double]
  mut drift_detected : Bool
}

///|
/// Create an `Adwin` drift detector with sensitivity `delta`.
pub fn Adwin::new(delta~ : Double = 0.05) -> Adwin {
  { delta, window: [], drift_detected: false, }
}

///|
/// Observe a new stream value and return `true` when distribution drift is detected.
pub fn Adwin::update(self : Adwin, x : Double) -> Bool {
  self.window.push(x)
  let n = self.window.length()
  if n < 10 {
    self.drift_detected = false
    return false
  }
  let mid = n / 2
  let mut m1 = 0.0
  let mut m2 = 0.0
  for i = 0; i < mid; i = i + 1 {
    m1 += self.window[i]
  }
  for i = mid; i < n; i = i + 1 {
    m2 += self.window[i]
  }
  m1 = m1 / mid.to_double()
  m2 = m2 / (n - mid).to_double()
  let eps = (0.5 *
  @math.ln(4.0 / self.delta) *
  (1.0 / mid.to_double() + 1.0 / (n - mid).to_double())).sqrt()
  if (m1 - m2).abs() > eps {
    self.drift_detected = true
    let kept : Array[Double] = []
    for i = mid; i < n; i = i + 1 {
      kept.push(self.window[i])
    }
    self.window.clear()
    for v in kept {
      self.window.push(v)
    }
    true
  } else {
    self.drift_detected = false
    false
  }
}

///|
/// Page-Hinkley sequential change-point detector.
pub struct PageHinkley {
  delta : Double
  threshold : Double
  mut count : Int32
  mut mean : Double
  mut cum_sum : Double
  mut min_sum : Double
}

///|
/// Create a `PageHinkley` drift detector.
pub fn PageHinkley::new(
  delta~ : Double = 0.005,
  threshold~ : Double = 15.0,
) -> PageHinkley {
  { delta, threshold, count: 0, mean: 0.0, cum_sum: 0.0, min_sum: 0.0, }
}

///|
/// Update `PageHinkley` with a new residual/error value; returns `true` on drift.
pub fn PageHinkley::update(self : PageHinkley, x : Double) -> Bool {
  self.count = self.count + 1
  self.mean = self.mean + (x - self.mean) / self.count.to_double()
  self.cum_sum = self.cum_sum + (x - self.mean - self.delta)
  if self.cum_sum < self.min_sum {
    self.min_sum = self.cum_sum
  }
  self.cum_sum - self.min_sum > self.threshold
}

///|
/// Gama et al. Drift Detection Method (`DDM`) tracking binary error rate and standard deviation.
pub struct Ddm {
  min_samples : Int32
  drift_level : Double
  mut count : Int32
  mut err_rate : Double
  mut p_min : Double
  mut s_min : Double
}

///|
/// Create a `Ddm` detector requiring `min_samples` observations before signaling drift.
pub fn Ddm::new(min_samples~ : Int32 = 30, drift_level~ : Double = 3.0) -> Ddm {
  {
    min_samples,
    drift_level,
    count: 0,
    err_rate: 1.0,
    p_min: 1.0e300,
    s_min: 1.0e300,
  }
}

///|
/// Update `Ddm` with a binary error (`true` when prediction was wrong); returns `true` on drift.
pub fn Ddm::update(self : Ddm, is_error : Bool) -> Bool {
  self.count = self.count + 1
  let e = if is_error { 1.0 } else { 0.0 }
  if self.count == 1 {
    self.err_rate = e
  } else {
    self.err_rate = self.err_rate + (e - self.err_rate) / self.count.to_double()
  }
  if self.count < self.min_samples {
    return false
  }
  let p = self.err_rate
  let s = (p * (1.0 - p) / self.count.to_double()).sqrt()
  if p + s < self.p_min + self.s_min {
    self.p_min = p
    self.s_min = s
  }
  if p + s > self.p_min + self.drift_level * self.s_min {
    self.count = 0
    self.err_rate = 1.0
    self.p_min = 1.0e300
    self.s_min = 1.0e300
    true
  } else {
    false
  }
}
