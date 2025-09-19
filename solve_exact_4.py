import time

import numpy as np
from numba import njit

from libs import vectors_probs


@njit
def solve_E_numba_4d(accept_costs, probs, eps=1e-6):
  idx = np.argsort(accept_costs)
  total_p = np.float32(0.0)
  total_const = np.float32(0.0)
  
  for i in range(17):
    if i < 16:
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
def build_dp_full_float32_4d(R, C1, C2, C3, C4, probs):
  dp = np.zeros((R + 1, C1 + 1, C2 + 1, C3 + 1, C4 + 1), dtype=np.float32)
  
  for c1 in range(C1 + 1):
    for c2 in range(C2 + 1):
      for c3 in range(C3 + 1):
        for c4 in range(C4 + 1):
          dp[0, c1, c2, c3, c4] = np.float32(0.0) if c1 <= 0 and c2 <= 0 and c3 <= 0 and c4 <= 0 else np.float32(1e9)
  
  for r in range(1, R + 1):
    for c1 in range(C1 + 1):
      for c2 in range(C2 + 1):
        for c3 in range(C3 + 1):
          for c4 in range(C4 + 1):
            c1_ = max(0, c1 - 1)
            c2_ = max(0, c2 - 1)
            c3_ = max(0, c3 - 1)
            c4_ = max(0, c4 - 1)
            
            costs = np.array([
              dp[r - 1, c1, c2, c3, c4],  # 0 0 0 0
              dp[r - 1, c1_, c2, c3, c4],  # 1 0 0 0
              dp[r - 1, c1, c2_, c3, c4],  # 0 1 0 0
              dp[r - 1, c1_, c2_, c3, c4],  # 1 1 0 0
              dp[r - 1, c1, c2, c3_, c4],  # 0 0 1 0
              dp[r - 1, c1_, c2, c3_, c4],  # 1 0 1 0
              dp[r - 1, c1, c2_, c3_, c4],  # 0 1 1 0
              dp[r - 1, c1_, c2_, c3_, c4],  # 1 1 1 0
              dp[r - 1, c1, c2, c3, c4_],  # 0 0 0 1
              dp[r - 1, c1_, c2, c3, c4_],  # 1 0 0 1
              dp[r - 1, c1, c2_, c3, c4_],  # 0 1 0 1
              dp[r - 1, c1_, c2_, c3, c4_],  # 1 1 0 1
              dp[r - 1, c1, c2, c3_, c4_],  # 0 0 1 1
              dp[r - 1, c1_, c2, c3_, c4_],  # 1 0 1 1
              dp[r - 1, c1, c2_, c3_, c4_],  # 0 1 1 1
              dp[r - 1, c1_, c2_, c3_, c4_]  # 1 1 1 1
            ], dtype=np.float32)
            
            dp[r, c1, c2, c3, c4] = solve_E_numba_4d(costs, probs)
  
  return dp


R, C1, C2, C3, C4 = 450, 260, 0, 150, 250
R, C1, C2, C3, C4 = 450, 280, 0, 150, 330
print((R + 1) * (C1 + 1) * (C2 + 1) * (C3 + 1) * (C4 + 1) // 10 ** 6)

vectors, probs = vectors_probs(2)
s1 = time.time()
dp = build_dp_full_float32_4d(R, C1, C2, C3, C4, probs)  # 4901 sec
np.save('dp_2', dp)
print("--- %s seconds ---" % (time.time() - s1))
