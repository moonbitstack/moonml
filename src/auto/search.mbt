// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Grid search result holding the best parameter vector and score.
pub(all) struct SearchResult {
  best_idx : Int32
  best_score : Double
  scores : Array[Double]
  evaluated_budget : Int32
}

///|
/// Exhaustively evaluate every candidate in `grid` using `eval_fn(idx, budget)`.
pub fn grid_search(
  n_candidates : Int32,
  budget : Int32,
  eval_fn : (Int32, Int32) -> Double raise @spec.Refused,
) -> SearchResult raise @spec.Refused {
  if n_candidates <= 0 || budget <= 0 {
    raise @spec.Refused::Param(
      "grid_search requires positive candidates and budget",
    )
  }
  let scores = Array::make(n_candidates, 1.0e300)
  let mut best_idx = 0
  let mut best_score = 1.0e300
  let mut spent = 0
  for i = 0; i < n_candidates; i = i + 1 {
    let s = eval_fn(i, budget)
    scores[i] = s
    spent += budget
    if s < best_score {
      best_score = s
      best_idx = i
    }
  }
  { best_idx, best_score, scores, evaluated_budget: spent, }
}

///|
/// Random search sampling `n_trials` distinct candidate indices deterministically.
pub fn random_search(
  n_candidates : Int32,
  n_trials : Int32,
  budget : Int32,
  eval_fn : (Int32, Int32) -> Double raise @spec.Refused,
  seed~ : UInt64 = 42UL,
) -> SearchResult raise @spec.Refused {
  if n_candidates <= 0 || n_trials <= 0 || budget <= 0 {
    raise @spec.Refused::Param("random_search requires positive inputs")
  }
  let k = if n_trials < n_candidates { n_trials } else { n_candidates }
  let scores : Array[Double] = []
  let mut best_idx = 0
  let mut best_score = 1.0e300
  let mut state = seed * 6364136223846793005UL + 1442695040888963407UL
  let mut spent = 0
  for _t = 0; _t < k; _t = _t + 1 {
    state = state * 6364136223846793005UL + 1442695040888963407UL
    let idx = (state % n_candidates.to_uint64()).to_int()
    let s = eval_fn(idx, budget)
    scores.push(s)
    spent += budget
    if s < best_score {
      best_score = s
      best_idx = idx
    }
  }
  { best_idx, best_score, scores, evaluated_budget: spent, }
}

///|
/// Successive halving multi-fidelity search (`HalvingSearch`) minimizing `eval_fn(idx, rung_budget)`.
pub fn halving_search(
  n_candidates : Int32,
  min_budget : Int32,
  max_budget : Int32,
  eta~ : Int32 = 2,
  eval_fn : (Int32, Int32) -> Double raise @spec.Refused,
) -> SearchResult raise @spec.Refused {
  if n_candidates <= 0 || min_budget <= 0 || max_budget < min_budget || eta < 2 {
    raise @spec.Refused::Param("halving_search: invalid budget or eta")
  }
  let mut active : Array[Int32] = Array::makei(n_candidates, i => i)
  let mut cur_budget = min_budget
  let last_scores = Array::make(n_candidates, 1.0e300)
  let mut spent = 0
  while !active.is_empty() {
    let rung_pairs : Array[(Int32, Double)] = []
    for idx in active {
      let s = eval_fn(idx, cur_budget)
      last_scores[idx] = s
      rung_pairs.push((idx, s))
      spent += cur_budget
    }
    rung_pairs.sort_by((a, b) => a.1.compare(b.1))
    if cur_budget >= max_budget || rung_pairs.length() == 1 {
      return {
        best_idx: rung_pairs[0].0,
        best_score: rung_pairs[0].1,
        scores: last_scores,
        evaluated_budget: spent,
      }
    }
    let keep = {
      let k = rung_pairs.length() / eta
      if k < 1 {
        1
      } else {
        k
      }
    }
    let next : Array[Int32] = []
    for i = 0; i < keep; i = i + 1 {
      next.push(rung_pairs[i].0)
    }
    active = next
    let nb = cur_budget * eta
    cur_budget = if nb > max_budget { max_budget } else { nb }
  }
  {
    best_idx: 0,
    best_score: 1.0e300,
    scores: last_scores,
    evaluated_budget: spent,
  }
}

///|
/// FLAML-style cost-frugal local step search (`Cfo`) starting from `x0`.
pub fn cfo_search(
  x0 : Array[Double],
  step_init~ : Double = 0.5,
  max_evals~ : Int32 = 24,
  objective : (Array[Double]) -> Double,
) -> (Array[Double], Double) {
  let best_x = x0.copy()
  let mut best_y = objective(best_x)
  let mut step = step_init
  let mut evals = 1
  while evals < max_evals && step > 1.0e-6 {
    let mut improved = false
    for j = 0; j < best_x.length() && evals < max_evals; j = j + 1 {
      for dir in [1.0, -1.0] {
        if evals >= max_evals {
          break
        }
        let cand = best_x.copy()
        cand[j] = cand[j] + dir * step
        let y = objective(cand)
        evals += 1
        if y < best_y {
          best_y = y
          best_x[j] = cand[j]
          improved = true
        }
      }
    }
    if !improved {
      step = step * 0.5
    }
  }
  (best_x, best_y)
}
