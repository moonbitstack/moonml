///|
/// Minimum spanning tree over mutual-reachability distances computed via `@moongraph/tree`.
pub(all) struct MutualReachMst {
  edges : Array[(Int32, Int32, Double)]
  core_distances : Array[Double]
  total_weight : Double
}

///|
/// Build an HDBSCAN mutual-reachability MST reusing `@moongraph/tree.minimum_spanning`.
pub fn hdbscan_mst(
  x : @moonvec.NDArray,
  min_samples~ : Int32 = 3,
) -> MutualReachMst raise @spec.Refused {
  let (n, d, data) = @spec.to_flat_2d(x)
  if n < 2 {
    raise @spec.Refused::Shape("hdbscan_mst requires at least 2 samples")
  }
  if min_samples < 1 {
    raise @spec.Refused::Param("min_samples must be >= 1")
  }
  let dists = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let ri = row_slice(data, d, i)
    for j = i + 1; j < n; j = j + 1 {
      let dist = sq_dist(ri, row_slice(data, d, j)).sqrt()
      dists[i * n + j] = dist
      dists[j * n + i] = dist
    }
  }
  let k = if min_samples < n { min_samples } else { n - 1 }
  let core_distances = Array::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    let nbrs : Array[Double] = []
    for j = 0; j < n; j = j + 1 {
      if i != j {
        nbrs.push(dists[i * n + j])
      }
    }
    nbrs.sort()
    core_distances[i] = nbrs[k - 1]
  }
  let g : @moongraph.Graph[Int32, Double] = @moongraph.Graph::new(
    directed=false,
  )
  for i = 0; i < n; i = i + 1 {
    let _ = g.add_node(i)
  }
  for i = 0; i < n; i = i + 1 {
    for j = i + 1; j < n; j = j + 1 {
      let mr = core_distances[i].max(core_distances[j]).max(dists[i * n + j])
      let _ = g.add_edge(i, j, mr)
    }
  }
  let span = @tree.minimum_spanning(
    g,
    weight=g.weights(fn(w) { w }),
    kind=@tree.SpanningMethod::Kruskal,
  ) catch {
    e => raise @spec.Refused::Data(@debug.to_string(e))
  }
  let edges : Array[(Int32, Int32, Double)] = []
  for eid in span.edges {
    let (u, v) = g.endpoints(eid)
    edges.push((u, v, g.edge_data(eid)))
  }
  edges.sort_by(fn(a, b) {
    if a.2 < b.2 {
      -1
    } else if a.2 > b.2 {
      1
    } else {
      0
    }
  })
  { edges, core_distances, total_weight: span.weight, }
}

///|
/// Cut a mutual-reachability MST at `max_edge_weight` and label clusters of size >= `min_cluster_size`.
/// Noise points receive label `-1`.
pub fn hdbscan_cut_clusters(
  mst : MutualReachMst,
  n_samples : Int32,
  min_cluster_size~ : Int32 = 2,
  max_edge_weight~ : Double = 1.0e300,
) -> Array[Int32] {
  let parent = Array::makei(n_samples, fn(i) { i })
  let find = fn(start : Int32) -> Int32 {
    let mut r = start
    while parent[r] != r {
      r = parent[r]
    }
    let mut cur = start
    while parent[cur] != r {
      let nxt = parent[cur]
      parent[cur] = r
      cur = nxt
    }
    r
  }
  for e in mst.edges {
    if e.2 <= max_edge_weight {
      let ra = find(e.0)
      let rb = find(e.1)
      if ra != rb {
        parent[rb] = ra
      }
    }
  }
  let counts : Map[Int32, Int32] = Map([])
  for i = 0; i < n_samples; i = i + 1 {
    let r = find(i)
    counts[r] = counts.get(r).unwrap_or(0) + 1
  }
  let assign : Map[Int32, Int32] = Map([])
  let mut next_id = 0
  let labels = Array::make(n_samples, -1)
  for i = 0; i < n_samples; i = i + 1 {
    let r = find(i)
    if counts.get(r).unwrap_or(0) >= min_cluster_size {
      match assign.get(r) {
        Some(cid) => labels[i] = cid
        None => {
          assign[r] = next_id
          labels[i] = next_id
          next_id += 1
        }
      }
    }
  }
  labels
}
