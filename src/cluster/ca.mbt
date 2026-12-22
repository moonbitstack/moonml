///|
/// Outer-totalistic 2D cellular automaton step (default rule: Conway's Game of Life `B3/S23`).
pub fn ca_step_2d(
  grid : Array[Array[Bool]],
  toroidal~ : Bool = true,
) -> Array[Array[Bool]] {
  let rows = grid.length()
  if rows == 0 {
    return []
  }
  let cols = grid[0].length()
  Array::makei(rows, fn(r) {
    Array::makei(cols, fn(c) {
      let mut neighbors = 0
      for dr = -1; dr <= 1; dr = dr + 1 {
        for dc = -1; dc <= 1; dc = dc + 1 {
          if dr == 0 && dc == 0 {
            continue
          }
          let nr = if toroidal { (r + dr + rows) % rows } else { r + dr }
          let nc = if toroidal { (c + dc + cols) % cols } else { c + dc }
          if nr >= 0 && nr < rows && nc >= 0 && nc < cols && grid[nr][nc] {
            neighbors = neighbors + 1
          }
        }
      }
      if grid[r][c] {
        neighbors == 2 || neighbors == 3
      } else {
        neighbors == 3
      }
    })
  })
}
