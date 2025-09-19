use std::cmp::Ordering;


fn solve_e_numba(accept_costs: &[f32; 4], probs: &[f32; 4], eps: f32) -> f32 {
  let mut idx = [0, 1, 2, 3];
  idx.sort_by(|&i, &j| {
    accept_costs[i]
      .partial_cmp(&accept_costs[j])
      .unwrap_or(Ordering::Equal)
  });

  let mut total_p: f32 = 0.0;
  let mut total_const: f32 = 0.0;

  for i in 0..5 {
    let (a, p) = if i < 4 {
      (accept_costs[idx[i]], probs[idx[i]])
    } else {
      (1e20f32, 0.0f32)
    };

    let candidate = if total_p > eps {
      (total_const + (1.0 - total_p)) / total_p
    } else {
      1e20f32
    };

    if candidate + 1.0 <= a + eps {
      return candidate;
    }

    total_const += a * p;
    total_p += p;
  }

  1e20f32
}


fn build_dp_full_float32(R: usize, C1: usize, C2: usize, probs: [f32; 4]) -> Vec<Vec<Vec<f32>>> {
  let mut dp = vec![vec![vec![0f32; C2 + 1]; C1 + 1]; R + 1];

  for c1 in 0..=C1 {
    for c2 in 0..=C2 {
      dp[0][c1][c2] = if c1 == 0 && c2 == 0 { 0.0 } else { 1e9f32 };
    }
  }

  for r in 1..=R {
    for c1 in 0..=C1 {
      for c2 in 0..=C2 {
        let c1_ = if c1 > 0 { c1 - 1 } else { 0 };
        let c2_ = if c2 > 0 { c2 - 1 } else { 0 };

        let costs = [
          dp[r - 1][c1][c2],
          dp[r - 1][c1_][c2],
          dp[r - 1][c1][c2_],
          dp[r - 1][c1_][c2_],
        ];

        dp[r][c1][c2] = solve_e_numba(&costs, &probs, 1e-6f32);
      }
    }
  }

  dp
}

fn main() {
  let probs = [0.499, 0.1785, 0.1785, 0.144];
  let dp = build_dp_full_float32(50, 20, 20, probs);
}