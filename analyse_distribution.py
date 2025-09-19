import json
from pathlib import Path

import numpy as np

from libs import ALL_ATTRIBUTES, vec_to_int, attributes_to_vec


def format_arr(arr) -> str:
  return np.array2string(
    arr,
    formatter={'float_kind': lambda x: f"{float(x):.7f}"},
    separator=', ',
    max_line_width=np.inf
  )

def read_data(game_id: int, scenario: int) -> np.ndarray[float]:
  filename = f"history_data/scenario_{scenario}/{game_id}.json"
  try:
    with open(filename, "r", encoding="utf-8") as f:
      data = json.load(f)
  except:
    raise Exception(f'File is corrupted {game_id}')

  attributes = ALL_ATTRIBUTES[scenario]
  cnt = [0] * (1 << len(attributes))
  for d in data:
    cnt[vec_to_int(attributes_to_vec(d, scenario))] += 1

  return np.array(cnt), len(data)

def analyse_all(scenario: int) -> None:
  total_cnts = np.array([0.] * (1 << len(ALL_ATTRIBUTES[scenario])))
  total, game_id = 0, ''
  for path in Path(f'history_data/scenario_{scenario}').glob("*.json"):
    game_id = path.stem
    cnts, num = read_data(game_id, scenario)
    total_cnts += cnts
    total += num
    print(game_id, format_arr(cnts / num), num)
  print('--------------- AGGREGATED DISTRIBUTION ---------------')
  print(' ' * len(game_id), format_arr(total_cnts / total), total)



analyse_all(2)

