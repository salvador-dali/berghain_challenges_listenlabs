import time
from functools import lru_cache
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog

from libs import get_distribution, CONSTRAINTS, int_to_vec


class Solver:
  def __init__(self, scenario: int):
    # Probabilities of each vector. Length is T = 2^m
    self.distribution: List[float] = np.array(get_distribution(scenario))

    # All 0/1 vectors. Should be same order as distribution. Shape is T x m
    self.vectors = np.array([int_to_vec(v, scenario=scenario) for v in range(1 << len(CONSTRAINTS[scenario]))])

    self.m: int = self.vectors.shape[1]

    # Number of spots left in the simulation
    self.spots_left: int = 1000

    # Array of the number of required people. Length is m
    self.constraints: List[int] = CONSTRAINTS[scenario]

  def is_terminal(self, C: Tuple[int, ...], r: int, d: int) -> Tuple[bool, float]:
    if max(C) > r:
      # Even if at each step you get vector of once, you need max(C) vectors, and you have
      # only `r` spaces left
      return True, float('inf')

    if d == 0:
      # Reached maximum depth
      return True, self.f_heuristic(C, r)

    if all(c == 0 for c in C):
      # Constraints satisfied, no need to reject people
      return True, 0

    if r == 0:
      # Out of space, but still have constraints
      return True, float('inf')

    return False, None

  @lru_cache(maxsize=None)
  def f(self, C: Tuple[int, ...], r: int, d: int) -> float:
    is_done, score = self.is_terminal(C, r, d)
    if is_done:
      return score

    score = 0
    for i in range(len(self.vectors)):
      prob = float(self.distribution[i])
      vector = tuple(self.vectors[i].tolist())
      _, cost = self.f_v(C, r, vector, d)
      score += prob * cost

    return score

  @lru_cache(maxsize=None)
  def f_v(self, C: Tuple[int, ...], r: int, V: Tuple[int, ...], d: int) -> Tuple[bool, float]:
    # Is_accept, cost
    cost_accept = self.f(tuple([max(0, c - v) for c, v in zip(C, V)]), r - 1, d - 1)
    cost_reject = 1 + self.f(C, r, d - 1)

    if cost_accept <= cost_reject:
      return True, cost_accept

    return False, cost_reject

  def f_heuristic(self, C: Tuple[int, ...], r: int) -> float:
    # I have this function, do not implement it. This is just a stab

    # Objective: maximize sum p_v * alpha_v  -> linprog minimizes, so use negative
    c_obj = -self.distribution.copy()

    # Constraints: for each attribute i:
    # sum_v p_v * alpha_v * (R*v_i - c_i) >= 0  -> convert to -sum... <= 0 for linprog
    A, b = [], []
    for i in range(self.m):
      A.append(-self.distribution * (r * self.vectors[:, i] - C[i]))
      b.append(0)

    # bounds 0 <= alpha_v <= 1
    bounds = [(0.0, 1.0) for _ in range(len(self.distribution))]
    res = linprog(c=c_obj, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method='highs')

    if not res.success:
      raise RuntimeError("LP failed: " + res.message)

    # overall acceptance rate. Probability that a random person from distribution will be accepted
    q = float(np.dot(self.distribution, res.x))
    if q == 0:
      return float('inf')  # impossible to accept anyone

    return r * (1 - q) / q


s = Solver(1)

start_time = time.time()
out = s.f_v((4, 3), 7, (1, 1), 16)
print(out)
print(time.time() - start_time)
