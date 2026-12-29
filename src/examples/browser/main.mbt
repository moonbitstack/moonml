///|
fn matrix_of_points(
  pts : Array[(Double, Double, Int32)],
) -> @moonvec.NDArray raise {
  let flat : Array[Double] = Array(capacity=pts.length() * 2)
  for p in pts {
    flat.push(p.0)
    flat.push(p.1)
  }
  @spec.from_flat_2d(pts.length(), 2, flat)
}

///|
fn grid_matrix(gw : Int32, gh : Int32) -> @moonvec.NDArray raise {
  let flat : Array[Double] = Array(capacity=gw * gh * 2)
  for j = 0; j < gh; j = j + 1 {
    let y = 1.0 - (j.to_double() + 0.5) / gh.to_double()
    for i = 0; i < gw; i = i + 1 {
      flat.push((i.to_double() + 0.5) / gw.to_double())
      flat.push(y)
    }
  }
  @spec.from_flat_2d(gw * gh, 2, flat)
}

///|
fn count_correct(ys : Array[Double], pred : Array[Double]) -> Int32 {
  let mut ok = 0
  for i = 0; i < ys.length(); i = i + 1 {
    let cls = if pred[i] >= 0.5 { 1.0 } else { 0.0 }
    if cls == ys[i] {
      ok = ok + 1
    }
  }
  ok
}

///|
fn parse_points(root : Json) -> Array[(Double, Double, Int32)] raise BadInput {
  let items = match root {
    Object(m) =>
      match m.get("points") {
        Some(Array(items)) => items
        Some(_) => raise BadInput("`points` must be an array")
        None => raise BadInput("missing `points`")
      }
    _ => raise BadInput("request must be a JSON object")
  }
  let pts : Array[(Double, Double, Int32)] = []
  for item in items {
    match item {
      Object(_) => {
        let x = field_double(item, "x", 0.0)
        let y = field_double(item, "y", 0.0)
        let c = field_double(item, "c", 0.0).to_int()
        if x < 0.0 || x > 1.0 || y < 0.0 || y > 1.0 {
          raise BadInput("sample outside the unit square")
        }
        pts.push((x, y, if c == 1 { 1 } else { 0 }))
      }
      _ => raise BadInput("each sample must be an object")
    }
  }
  pts
}

///|
fn clamp_double(v : Double, lo : Double, hi : Double) -> Double {
  if v < lo {
    lo
  } else if v > hi {
    hi
  } else {
    v
  }
}

///|
fn train_json(request : String) -> Json raise {
  let root = @json.parse(request)
  let algo = field_string(root, "algo", "logistic")
  let gw = clamp_int(field_double(root, "gw", 96.0), 8, 240)
  let gh = clamp_int(field_double(root, "gh", 64.0), 8, 180)
  let pts = parse_points(root)
  let n = pts.length()
  if n < 2 {
    raise BadInput("at least two samples are required")
  }
  let ys_d : Array[Double] = []
  let ys_i : Array[Int32] = []
  for p in pts {
    ys_i.push(p.2)
    ys_d.push(p.2.to_double())
  }
  let x = matrix_of_points(pts)
  let g = grid_matrix(gw, gh)
  let cells = gw * gh
  let grid : Array[Double] = Array::make(cells, 0.0)
  let mut metric = "accuracy"
  let mut value = 0.0
  let centroids : Array[Array[Double]] = []
  if algo == "ridge" {
    let alpha = clamp_double(field_double(root, "alpha", 0.25), 0.05, 10.0)
    let model = @moonml.ridge(alpha~).fit(x, ys_d)
    let scores = model.predict(g)
    for i = 0; i < cells; i = i + 1 {
      grid[i] = round_digit(scores[i])
    }
    let pred = model.predict(x)
    value = count_correct(ys_d, pred).to_double() / n.to_double()
  } else if algo == "logistic" {
    let c = clamp_double(field_double(root, "c", 8.0), 0.25, 32.0)
    let model = @moonml.logistic(c~).fit(x, ys_i)
    let scores = model.predict_proba(g)
    let (_, cols, data) = @spec.to_flat_2d(scores)
    for i = 0; i < cells; i = i + 1 {
      grid[i] = round_digit(data[i * cols + 1])
    }
    let pred = model.predict(x)
    value = @spec.accuracy_score(ys_i, pred)
  } else if algo == "forest" {
    let n_estimators = clamp_int(
      field_double(root, "n_estimators", 12.0),
      2,
      36,
    )
    let max_depth = clamp_int(field_double(root, "max_depth", 4.0), 1, 8)
    let model = @tree.RandomForestRegressor::new(
      n_estimators~,
      max_depth~,
      seed=42,
    ).fit(x, ys_d)
    let scores = model.predict(g)
    for i = 0; i < cells; i = i + 1 {
      grid[i] = round_digit(scores[i])
    }
    let pred = model.predict(x)
    value = count_correct(ys_d, pred).to_double() / n.to_double()
  } else if algo == "gbdt" {
    let n_estimators = clamp_int(
      field_double(root, "n_estimators", 24.0),
      4,
      60,
    )
    let max_depth = clamp_int(field_double(root, "max_depth", 2.0), 1, 4)
    let model = @moonml.gbdt(n_estimators~, learning_rate=0.2, max_depth~).fit(
      x, ys_d,
    )
    let scores = model.predict(g)
    for i = 0; i < cells; i = i + 1 {
      grid[i] = round_digit(scores[i])
    }
    let pred = model.predict(x)
    value = count_correct(ys_d, pred).to_double() / n.to_double()
  } else if algo == "knn" {
    let k = clamp_int(field_double(root, "k", 5.0), 1, n)
    let model = @neighbors.KNeighborsClassifier::new(
      k~,
      backend=@neighbors.IndexBackend::Flat,
      metric=@index.Metric::L2,
    ).fit(x, ys_i)
    let labels = model.predict(g)
    for i = 0; i < cells; i = i + 1 {
      grid[i] = if labels[i] == 1 { 9.0 } else { 0.0 }
    }
    let pred = model.predict(x)
    value = @spec.accuracy_score(ys_i, pred)
  } else if algo == "kmeans" {
    let k = clamp_int(field_double(root, "k", 2.0), 2, 4)
    if n < k {
      raise BadInput("KMeans needs at least k samples")
    }
    let model = @moonml.kmeans(k~).fit(x)
    let labels = model.predict(g)
    for i = 0; i < cells; i = i + 1 {
      grid[i] = labels[i].to_double() * 9.0 / (k - 1).to_double()
    }
    metric = "inertia"
    value = model.inertia
    for c in model.centroids {
      let row : Array[Double] = []
      for v in c {
        row.push(v)
      }
      centroids.push(row)
    }
  } else {
    raise BadInput("unknown algorithm: " + algo)
  }
  let pairs : Array[(String, Json)] = [
    ("ok", Json::boolean(true)),
    ("algo", Json::string(algo)),
    ("gw", Json::number(gw.to_double())),
    ("gh", Json::number(gh.to_double())),
    ("metric", Json::string(metric)),
    ("value", Json::number(value)),
    ("grid", jarr(grid)),
  ]
  if centroids.length() > 0 {
    let rows : Array[Json] = centroids.map(fn(row) { jarr(row) })
    pairs.push(("centroids", Json::array(rows)))
  }
  Json::object(Map(pairs))
}

///|
fn lcg(state : Int32) -> (Int32, Double) {
  let next = (state * 1664525 + 1013904223) & 0x7fffffff
  (next, next.to_double() / 2147483647.0)
}

///|
fn add_blob(
  pts : Array[(Double, Double, Int32)],
  cx : Double,
  cy : Double,
  count : Int32,
  spread : Double,
  cls : Int32,
  state0 : Int32,
) -> Int32 {
  let mut state = state0
  let mut added = 0
  let mut tries = 0
  while added < count && tries < count * 50 {
    tries = tries + 1
    let (s1, u1) = lcg(state)
    let (s2, u2) = lcg(s1)
    state = s2
    let x = cx + (u1 * 2.0 - 1.0) * spread
    let y = cy + (u2 * 2.0 - 1.0) * spread
    if x > 0.04 && x < 0.96 && y > 0.04 && y < 0.96 {
      pts.push((x, y, cls))
      added = added + 1
    }
  }
  state
}

///|
fn add_ring(
  pts : Array[(Double, Double, Int32)],
  cx : Double,
  cy : Double,
  inner : Double,
  outer : Double,
  count : Int32,
  cls : Int32,
  state0 : Int32,
) -> Int32 {
  let mut state = state0
  let mut added = 0
  let mut tries = 0
  while added < count && tries < count * 80 {
    tries = tries + 1
    let (s1, u1) = lcg(state)
    let (s2, u2) = lcg(s1)
    state = s2
    let x = cx + (u1 * 2.0 - 1.0) * outer
    let y = cy + (u2 * 2.0 - 1.0) * outer
    let d = (x - cx) * (x - cx) + (y - cy) * (y - cy)
    if d >= inner * inner &&
      d <= outer * outer &&
      x > 0.04 &&
      x < 0.96 &&
      y > 0.04 &&
      y < 0.96 {
      pts.push((x, y, cls))
      added = added + 1
    }
  }
  state
}

///|
fn dataset_json(kind : String) -> Json raise {
  let pts : Array[(Double, Double, Int32)] = []
  let mut state = 20261219
  if kind == "clusters" {
    state = add_blob(pts, 0.30, 0.66, 20, 0.11, 0, state)
    state = add_blob(pts, 0.70, 0.34, 20, 0.11, 1, state)
    state = add_blob(pts, 0.47, 0.53, 4, 0.04, 0, state)
    state = add_blob(pts, 0.56, 0.47, 4, 0.04, 1, state)
  } else if kind == "overlap" {
    state = add_blob(pts, 0.42, 0.60, 20, 0.17, 0, state)
    state = add_blob(pts, 0.58, 0.40, 20, 0.17, 1, state)
  } else if kind == "diagonal" {
    state = add_blob(pts, 0.67, 0.68, 18, 0.12, 0, state)
    state = add_blob(pts, 0.33, 0.32, 18, 0.12, 1, state)
  } else if kind == "xor" {
    state = add_blob(pts, 0.27, 0.73, 10, 0.12, 0, state)
    state = add_blob(pts, 0.73, 0.27, 10, 0.12, 0, state)
    state = add_blob(pts, 0.27, 0.27, 10, 0.12, 1, state)
    state = add_blob(pts, 0.73, 0.73, 10, 0.12, 1, state)
  } else if kind == "rings" {
    state = add_blob(pts, 0.50, 0.50, 16, 0.075, 0, state)
    state = add_ring(pts, 0.50, 0.50, 0.24, 0.34, 24, 1, state)
  } else {
    raise BadInput("unknown dataset: " + kind)
  }
  let out : Array[Json] = pts.map(fn(p) {
    obj([
      ("x", Json::number(p.0)),
      ("y", Json::number(p.1)),
      ("c", Json::number(p.2.to_double())),
    ])
  })
  obj([
    ("ok", Json::boolean(true)),
    ("name", Json::string(kind)),
    ("points", Json::array(out)),
  ])
}

///|
#export_name("moonml_train")
pub fn train(request : String) -> String {
  let outcome : Result[Json, String] = Ok(train_json(request)) catch {
    e => Err(error_message(e))
  }
  match outcome {
    Ok(j) => j.stringify()
    Err(message) => error_json(message).stringify()
  }
}

///|
#export_name("moonml_dataset")
pub fn dataset(kind : String) -> String {
  let outcome : Result[Json, String] = Ok(dataset_json(kind)) catch {
    e => Err(error_message(e))
  }
  match outcome {
    Ok(j) => j.stringify()
    Err(message) => error_json(message).stringify()
  }
}
