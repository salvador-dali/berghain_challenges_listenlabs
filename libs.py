from typing import List, Dict


ALL_ATTRIBUTES = [
  [],
  ['well_dressed', 'young'],
  ['techno_lover', 'well_connected', 'creative', 'berlin_local'],
  ['underground_veteran', 'international', 'fashion_forward', 'queer_friendly', 'vinyl_collector', 'german_speaker']
]

# Distribution estimated based on historical data in `analyse_distribution.py` analysis
DISTRIBUTION = [
  [],
  [0.499, 0.1785, 0.1785, 0.1440],  # Exact
  [0.0334543, 0.4185652, 0.0325640, 0.0969033, 0.0010648, 0.0059122, 0.0025776, 0.0108480, 0.0479481, 0.0139515, 0.2472447, 0.0470437, 0.0019232, 0.0070429, 0.0066762, 0.0262804],
  [0.0131728, 0.0068550, 0.0160926, 0.0426589, 0.0127105, 0.0127748, 0.1517453, 0.2622082, 0.0002436, 0.0005700, 0.0003967, 0.0011480, 0.0008675, 0.0019768, 0.0019755, 0.0044921, 0.0001878, 0.0015066, 0.0001878, 0.0011611, 0.0000972, 0.0005070, 0.0005024, 0.0013161, 0.0002154, 0.0009693, 0.0002877, 0.0010784, 0.0005884, 0.0016780, 0.0009536, 0.0027149, 0.0224262, 0.1580900, 0.0060912, 0.0134913, 0.0635621, 0.1044925, 0.0205900, 0.0252075, 0.0003074, 0.0017765, 0.0003566, 0.0008964, 0.0010764, 0.0026263, 0.0013844, 0.0032574, 0.0007461, 0.0068622, 0.0004591, 0.0041099, 0.0003356, 0.0020306, 0.0002128, 0.0013437, 0.0004387, 0.0029730, 0.0004407, 0.0025133, 0.0006732, 0.0023038, 0.0010810, 0.0040041]
]

CONSTRAINTS = [
  [],
  [600, 600],
  [650, 450, 300, 750],
  [500, 650, 550, 250, 200, 800]
]

# Best score achieved by me. Useful for early stopping
BEST_SCORES = [
  -1,
  718,
  3329,
  4107,
]

def vec_to_int(arr: List[int]) -> int:
  # Converts a binary vector of length `n` to an integer in [0, 2^n) range
  res, mul = 0, 1
  for v in arr:
    res += v * mul
    mul *= 2
  return res


def int_to_vec(v: int, scenario: int) -> List[int]:
  # Converts an integer in range [0, 2^ALL_ATTRIBUTES[scenario]) to a vector
  res, pos = [0] * len(ALL_ATTRIBUTES[scenario]), 0
  while v:
    res[pos] = v % 2
    v //= 2
    pos += 1
  return res


def attributes_to_vec(attr: Dict[str, bool], scenario: int) -> List[int]:
  return [int(attr[a]) for a in ALL_ATTRIBUTES[scenario]]


def get_distribution(scenario: int) -> List[float]:
  dist = DISTRIBUTION[scenario]  # can be approximate and not sum up to one
  norm = sum(dist)

  if not 0.9999 <= norm <= 1.0001:
    raise Exception(f'Seems like distribution is too crude. Sum is {norm}')

  return [v / norm for v in dist]


def vectors_probs(scenario: int):
  probs = get_distribution(scenario)
  vectors = [int_to_vec(v, scenario=scenario) for v in range(1 << len(CONSTRAINTS[scenario]))]
  return vectors, probs
