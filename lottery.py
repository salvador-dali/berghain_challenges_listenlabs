from scipy.stats import binom


PROBS = [None, 0.3225, 0.06227, 0.04614]
CONSTRAINTS = [None, 600, 300, 250]
BEST_RESULTS = [None, 675, 2906, 3940]


def probability(scenario: int) -> float:
  p = PROBS[scenario]
  n = 1000 + BEST_RESULTS[scenario]
  c = CONSTRAINTS[scenario]

  prob = 1 - binom.cdf(c - 1, n, p)
  print(f"P[X >= {c}] = {100 * prob:.4g} %")
  return prob


probability(1)
probability(2)
probability(3)
