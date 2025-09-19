from typing import List, Tuple

import numpy as np

from solver import Solver


def run_simulation(solver: Solver, max_steps: int = 10000, verbose: bool = False) -> int:
  rng = np.random.default_rng()
  rejections = 0

  for step in range(max_steps):
    if solver.spots_left == 0 and all(c == 0 for c in solver.constraints):
      return rejections

    idx = rng.choice(len(solver.distribution), p=solver.distribution)
    curr_vector = solver.vectors[idx].tolist()
    accepted = solver.step(curr_vector)
    if not accepted:
      rejections += 1

    if verbose and step % 100 == 0:
      print(f"Step {step}, spots_left={solver.spots_left} constraints={solver.constraints}, rejections={rejections}")

  raise Exception(f"Have not finished in {max_steps}")


def sweep_strategies(scenario: int, tau_values: List[float], noise_values: List[float], runs_per_setting: int = 10):
  """Try different tau and noise combinations"""
  results = {}
  for tau in tau_values:
    for noise in noise_values:
      tmp_res = []
      for run in range(runs_per_setting):
        solver = Solver(scenario, tau=tau, noise_scale=noise)
        rej = run_simulation(solver)
        tmp_res.append(rej)

      stats = {
        "min": int(np.min(tmp_res)),
        "max": int(np.max(tmp_res)),
        "avg": int(np.mean(tmp_res)),
        "std": int(np.std(tmp_res)),
      }
      results[(tau, noise)] = stats
      line = f"tau = {tau:4.2f}, noise = {noise:4.1f} -> min = {stats['min']:5d}, max = {stats['max']:5d}, avg = {stats['avg']:5d}, std = {stats['std']:5d}"
      print(line)

  return results


def simulation_stats(s: Solver):
  """Run multiple simulations with the same solver and prints stats about average and minimum"""
  arr = []
  for _ in range(200):
    arr.append(run_simulation(s))
    if len(arr) % 50 == 1:
      print(len(arr), sum(arr) / len(arr), min(arr))
  print(len(arr), sum(arr) / len(arr), min(arr))


def verify_exact_solver(positions: List[Tuple[int, List[int]]], scenario: int, num_iter: int = 100):
  """Helper to verify that the exact solver looks reasonable
  To do this it tries a real solver over num_iter times and compares this average against the value in the cache
  Results should not be too much off.

  Positions is a list of (R, C), where C is passed as a list
  """
  def build_solver(R: int, C: List[int]) -> Solver:
    s = Solver(scenario=scenario)
    s.spots_left = R
    s.constraints = C
    return s

  cache = np.load(f'cache/dp_{scenario}.npy')
  for R, C in positions:
    r1 = sum(run_simulation(build_solver(R, C)) for _ in range(num_iter)) / num_iter
    r2 = cache[R, *C]
    print(R, C, f"{r1:.1f}", f"{r2:.1f}")



cnt = [0] * 7
n, steps = 10, 3800
for _ in range(n):
  s = Solver(3)
  try:
    run_simulation(s, steps)
  except:
    pass
  
  cnt[0] += s.spots_left
  for i in range(len(s.constraints)):
    cnt[i + 1] += s.constraints[i]

cnt = [v // n for v in cnt]
prod = 1
for v in cnt:
  prod *= v
  
print(cnt)
print(prod // 10**6)
print(1000 * 750 * 300 * 450 * 650 // 10**6)