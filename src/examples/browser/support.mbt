///|
priv suberror BadInput {
  BadInput(String)
}

///|
fn obj(pairs : Array[(String, Json)]) -> Json {
  Json::object(Map(pairs))
}

///|
fn error_json(message : String) -> Json {
  obj([("ok", Json::boolean(false)), ("error", Json::string(message))])
}

///|
fn error_message(e : Error) -> String {
  match e {
    BadInput(message) => message
    _ => e.to_string()
  }
}

///|
fn field_double(
  j : Json,
  key : String,
  fallback : Double,
) -> Double raise BadInput {
  match j {
    Object(m) =>
      match m.get(key) {
        None => fallback
        Some(Number(v, ..)) => v
        Some(_) => raise BadInput("field `" + key + "` must be a number")
      }
    _ => raise BadInput("request must be a JSON object")
  }
}

///|
fn field_string(
  j : Json,
  key : String,
  fallback : String,
) -> String raise BadInput {
  match j {
    Object(m) =>
      match m.get(key) {
        None => fallback
        Some(String(s)) => s
        Some(_) => raise BadInput("field `" + key + "` must be a string")
      }
    _ => raise BadInput("request must be a JSON object")
  }
}

///|
fn clamp_int(v : Double, lo : Int32, hi : Int32) -> Int32 {
  let n = v.to_int()
  if n < lo {
    lo
  } else if n > hi {
    hi
  } else {
    n
  }
}

///|
fn clamp01(v : Double) -> Double {
  if v < 0.0 {
    0.0
  } else if v > 1.0 {
    1.0
  } else {
    v
  }
}

///|
fn round_digit(v : Double) -> Double {
  let d = (clamp01(v) * 9.0).round().to_int()
  d.to_double()
}

///|
fn jarr(xs : Array[Double]) -> Json {
  Json::array(xs.map(fn(x) { Json::number(x) }))
}
