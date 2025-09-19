from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog

from libs import get_distribution, CONSTRAINTS, int_to_vec, vec_to_int


class Solver:
  def __init__(
      self,
      scenario: int,
      threshold_early_game: int = -1,
      tau: float = 1.0,
      noise_scale: float = 0.0,
      use_cache: bool = False
  ):
    self.scenario = scenario

    # Probabilities of each vector. Length is T = 2^m
    self.distribution: List[float] = np.array(get_distribution(scenario))

    # All 0/1 vectors. Should be same order as distribution. Shape is T x m
    self.vectors = np.array([int_to_vec(v, scenario=scenario) for v in range(1 << len(CONSTRAINTS[scenario]))])

    self.m: int = self.vectors.shape[1]

    # Number of spots left in the simulation
    self.spots_left: int = 1000

    # Array of the number of required people. Length is m
    self.constraints: List[int] = CONSTRAINTS[scenario]

    # In early game we accept everything
    self.threshold_early_game: int = threshold_early_game
    self.person_num = 0

    self.alpha = []
    self.expected_future_rejections: float = 9999.0

    # For randomness in alpha stochastic
    self.tau: float = tau
    self.noise_scale: float = noise_scale

    self.cache = self.read_cache(use_cache, scenario)

  def read_cache(self, use_cache: bool, scenario: int):
    if not use_cache:
      return None

    print(f'Reading cache cache/dp_{scenario}.npy')
    return np.load(f'cache/dp_{scenario}.npy')

  def satisfy_constraints(self, v: List[int]) -> int:
    # Returns the number of constraints this vector satisfies
    return sum(1 for i in range(len(v)) if self.constraints[i] > 0 and v[i] == 1)

  def solve_stochastic(self) -> List[float]:
    """Returns
     - acceptance probability of each vector. Array of length m, where i-th pos is probability of vector i
    """
    # Objective: maximize sum p_v * alpha_v  -> linprog minimizes, so use negative
    c_obj = -self.distribution.copy()

    # Constraints: for each attribute i:
    # sum_v p_v * alpha_v * (R*v_i - c_i) >= 0  -> convert to -sum... <= 0 for linprog
    A, b = [], []
    for i in range(self.m):
      A.append(-self.distribution * (self.spots_left * self.vectors[:, i] - self.constraints[i]))
      b.append(0)

    # bounds 0 <= alpha_v <= 1
    bounds = [(0.0, 1.0) for _ in range(len(self.distribution))]
    res = linprog(c=c_obj, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method='highs')

    if not res.success:
      raise RuntimeError(f"LP failed: {res.message}")

    # overall acceptance rate. Probability that a random person from distribution will be accepted
    q = np.dot(self.distribution, res.x)
    if q == 0:
      expected_rejections = float('inf')  # impossible to accept anyone
    else:
      expected_rejections = self.spots_left * (1 - q) / q

    alpha = res.x.tolist()
    alpha = self.perturb_alpha(alpha)

    # log some stats
    self.alpha = alpha
    self.expected_future_rejections = expected_rejections

    return alpha

  def update_on_accept(self, v: List[int]) -> None:
    # Accepted the event
    self.spots_left -= 1
    self.constraints = [max(0, self.constraints[i] - v[i]) for i in range(len(v))]

  def perturb_alpha(self, alpha: np.ndarray) -> np.ndarray:
    alpha = np.array(alpha)
    alpha = np.clip(alpha ** self.tau, 0.0, 1.0)
    if self.noise_scale > 0.0:
      noise = np.random.uniform(-self.noise_scale, self.noise_scale, size=len(alpha))
      alpha = np.clip(alpha + noise, 0.0, 1.0)

    return alpha.tolist()

  def is_accept(self, v: List[int]) -> bool:
    if self.scenario == 2 and (v[2] and self.constraints[2]):
      return True

    if self.scenario == 3 and (v[3] and self.constraints[3]):
      return True

    in_cache, res = self.is_result_in_cache(v)
    if in_cache:
      return res

    if self.person_num <= self.threshold_early_game and self.satisfy_constraints(v):
      return True

    alpha = self.solve_stochastic()
    if np.random.rand() > alpha[vec_to_int(v)]:
      return False

    return True

  def is_result_in_cache(self, v):
    if self.cache is None:
      return False, Tuple

    r = self.spots_left
    c = self.constraints

    shape = self.cache.shape
    if not (0 <= r < shape[0]):
      return False, None

    for i in range(len(c)):
      if not (0 <= c[i] < shape[i+1]):
        return False, None

    # Accept: consume one spot and subtract vector v (clamped at 0)
    new_c = tuple(max(0, c[i] - v[i]) for i in range(len(c)))
    accept_cost = self.cache[(r - 1,) + new_c]

    # Reject: same constraints, +1 rejection
    reject_cost = 1 + self.cache[(r,) + tuple(c)]

    return True, accept_cost <= reject_cost

  def step(self, v: List[int]) -> bool:
    self.person_num += 1

    if self.is_accept(v):
      self.update_on_accept(v)
      return True

    return False
