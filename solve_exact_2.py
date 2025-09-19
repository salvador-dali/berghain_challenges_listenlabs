import time

import numpy as np
from numba import njit, prange

from libs import vectors_probs


@njit
def solve_E_numba(accept_costs, probs, eps=1e-6):
  idx = np.argsort(accept_costs)
  total_p = np.float32(0.0)
  total_const = np.float32(0.0)
  
  for i in range(5):
    if i < 4:
      a = accept_costs[idx[i]]
      p = probs[idx[i]]
    else:
      a = np.float32(1e20)
      p = np.float32(0.0)
    
    candidate = (total_const + (1.0 - total_p)) / total_p if total_p > eps else np.float32(1e20)
    if candidate + 1.0 <= a + eps:
      return candidate
    
    total_const += a * p
    total_p += p
  
  return np.float32(1e20)


@njit
def build_dp_full_float32(R, C1, C2, probs):
  dp = np.zeros((R + 1, C1 + 1, C2 + 1), dtype=np.float32)
  
  for c1 in range(C1 + 1):
    for c2 in range(C2 + 1):
      dp[0, c1, c2] = np.float32(0.0) if c1 <= 0 and c2 <= 0 else np.float32(1e9)
  
  for r in range(1, R + 1):
    for c1 in range(C1 + 1):
      for c2 in range(C2 + 1):
        c1_ = max(0, c1 - 1)
        c2_ = max(0, c2 - 1)
        costs = np.array([
          dp[r - 1, c1, c2],
          dp[r - 1, c1_, c2],
          dp[r - 1, c1, c2_],
          dp[r - 1, c1_, c2_]
        ], dtype=np.float32)
        dp[r, c1, c2] = solve_E_numba(costs, probs)
  
  return dp


vectors, probs = vectors_probs(1)
s1 = time.time()
dp = build_dp_full_float32(1000, 600, 600, probs)
np.save('cache/dp_1', dp)
print("--- %s seconds ---" % (time.time() - s1))
