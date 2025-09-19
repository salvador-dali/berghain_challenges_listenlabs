import os
import re
from typing import Tuple, Dict, List, Any

import numpy as np


def parse_log_stats(file_path: str) -> Tuple[int, float]:
  """Parse a log file and extract:
    - number of rejections (int)
    - game duration in minutes (float)

  Returns 0, 0 if something misses
  """
  game_succeeded_pattern = r"Game succeeded with (\d+)"
  game_duration_pattern = r"Game duration: (\d+\.\d+) minutes"

  num_rejections, duration = 0, 0
  with open(file_path, 'r') as file:
    lines = file.readlines()

  for line in lines:
    match_succeeded = re.search(game_succeeded_pattern, line)
    if match_succeeded:
      num_rejections = int(match_succeeded.group(1))

    match_duration = re.search(game_duration_pattern, line)
    if match_duration:
      duration = float(match_duration.group(1))

  if num_rejections and duration:
    return num_rejections, duration

  return num_rejections, duration


def get_all_stats(scenario: int) -> List[Dict[str, Any]]:
  """Collect statistics for all log files in a given scenario folder.
  Returns a list of dicts with filename, rejections, and duration.
  """
  folder_path = f"logs/scenario_{scenario}/"
  games_data = []
  for filename in os.listdir(folder_path):
    num_rejections, duration = parse_log_stats(os.path.join(folder_path, filename))
    if num_rejections != 0 and duration != 0:
      games_data.append({
        "filename": filename,
        "rejections": num_rejections,
        "duration_min": duration
      })

  return games_data


def show_stats(scenario: int) -> None:
  games_data = get_all_stats(scenario)

  # Display the extracted data
  rejections, durations = [], []
  for game in games_data:
    rejections.append(game['rejections'])
    durations.append(game['duration_min'])
    print(f"{game['filename']}. Num rejections: {game['rejections']:5d}, Duration: {game['duration_min']} minutes")

  print()
  mean, std_dev = np.mean(rejections), np.std(rejections)
  print(f'Num rejections mean {mean:.1f}, std {std_dev:.1f}')

  mean, std_dev = np.mean(durations), np.std(durations)
  print(f'Time minutes   mean {mean:.1f}, std {std_dev:.1f}')


show_stats(2)