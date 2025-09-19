import time

import numpy as np
from numba import njit

from libs import vectors_probs


@njit
def solve_E_numba_6d(accept_costs, probs, eps=1e-6):
  idx = np.argsort(accept_costs)
  total_p = np.float32(0.0)
  total_const = np.float32(0.0)
  
  for i in range(65):
    if i < 64:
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
def build_dp_full_float32_6d(R, C1, C2, C3, C4, C5, C6, probs):
  dp = np.zeros((R + 1, C1 + 1, C2 + 1, C3 + 1, C4 + 1, C5 + 1, C6 + 1), dtype=np.float32)
  
  for c1 in range(C1 + 1):
    for c2 in range(C2 + 1):
      for c3 in range(C3 + 1):
        for c4 in range(C4 + 1):
          for c5 in range(C5 + 1):
            for c6 in range(C6 + 1):
              dp[0, c1, c2, c3, c4, c5, c6] = np.float32(0.0) if (
                    c1 == 0 and c2 == 0 and c3 == 0 and c4 == 0 and c5 == 0 and c6 == 0) else np.float32(1e9)
  
  for r in range(1, R + 1):
    for c1 in range(C1 + 1):
      for c2 in range(C2 + 1):
        for c3 in range(C3 + 1):
          for c4 in range(C4 + 1):
            for c5 in range(C5 + 1):
              for c6 in range(C6 + 1):
                c1_ = c1 - 1 if c1 > 0 else 0
                c2_ = c2 - 1 if c2 > 0 else 0
                c3_ = c3 - 1 if c3 > 0 else 0
                c4_ = c4 - 1 if c4 > 0 else 0
                c5_ = c5 - 1 if c5 > 0 else 0
                c6_ = c6 - 1 if c6 > 0 else 0
                
                costs = np.empty(64, dtype=np.float32)
                for mask in range(64):
                  i1 = c1_ if (mask & 1) else c1
                  i2 = c2_ if (mask & 2) else c2
                  i3 = c3_ if (mask & 4) else c3
                  i4 = c4_ if (mask & 8) else c4
                  i5 = c5_ if (mask & 16) else c5
                  i6 = c6_ if (mask & 32) else c6
                  costs[mask] = dp[r - 1, i1, i2, i3, i4, i5, i6]
                
                dp[r, c1, c2, c3, c4, c5, c6] = solve_E_numba_6d(costs, probs)
  
  return dp


R, C1, C2, C3, C4, C5, C6 = 50, 0, 10, 0, 10, 10, 10
R, C1, C2, C3, C4, C5, C6 = 150, 0, 90, 0, 40, 25, 110  # 2589
R, C1, C2, C3, C4, C5, C6 = 180, 0, 100, 0, 50, 35, 130

print((R + 1) * (C1 + 1) * (C2 + 1) * (C3 + 1) * (C4 + 1) * (C5 + 1) * (C6 + 1) // 10 ** 6)

vectors, probs = vectors_probs(3)
s1 = time.time()
dp = build_dp_full_float32_6d(R, C1, C2, C3, C4, C5, C6, probs)
np.save('dp_3', dp)
print("--- %s seconds ---" % (time.time() - s1))

# Average of column 1: 133.46. Max: 186
# Average of column 2: 0.00. Max: 0
# Average of column 3: 85.31. Max: 128
# Average of column 4: 0.00. Max: 0
# Average of column 5: 32.33. Max: 52
# Average of column 6: 19.08. Max: 39
# Average of column 7: 106.85. Max: 154
