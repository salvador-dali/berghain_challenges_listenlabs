import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional
import argparse

import requests

from libs import attributes_to_vec, BEST_SCORES
from solver import Solver

PLAYER_ID = 'YOUR_PLAYER_ID'
PREFIX = 'https://berghain.challenges.listenlabs.ai/'


@dataclass
class PersonInfo:
    pid_attr: Dict[str, bool]
    num_admitted: int
    num_rejected: int


class Game:

  def __init__(
      self,
      scenario: int,
      is_early_stopping: bool = False,
      tau: float = 1.0,
      noise_scale: float = 0.0,
      threshold_early_game: int = -1,
      use_cache: bool = False
  ):
    self.scenario: int = scenario
    self.game_id: str = ''
    self.step: int = 0
    self.person_info: PersonInfo = PersonInfo({}, 0, 0)
    self.solver = Solver(
      scenario=scenario,
      tau=tau,
      noise_scale=noise_scale,
      threshold_early_game=threshold_early_game,
      use_cache=use_cache
    )

    self.start_time = 0
    self.logger = None
    self.history = []
    self.is_early_stopping = is_early_stopping
    self.early_stopping_threshold = BEST_SCORES[scenario]

  def create_logger(self):
    log_file = f'{self.game_id}.txt'

    log_directory = f'logs/scenario_{self.scenario}'
    os.makedirs(log_directory, exist_ok=True)
    log_path = os.path.join(log_directory, log_file)

    self.logger = logging.getLogger(self.game_id)
    self.logger.setLevel(logging.INFO)

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    self.logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.WARNING)
    self.logger.addHandler(stream_handler)

    print(f"Logging file: {log_path}. Scenario {self.scenario}, Tau {self.solver.tau}, noise {self.solver.noise_scale}, threshold {self.solver.threshold_early_game}")

  @staticmethod
  def _get_request(url: str):
    while True:
      resp = requests.get(url)
      if resp.status_code == 200:
        return resp.json()

      if resp.status_code == 429:
        data = resp.json()
        reset_time_str = data.get("resetTime")
        if reset_time_str:
          # Parse ISO8601 UTC timestamp
          reset_dt = datetime.fromisoformat(reset_time_str.replace("Z", "+00:00"))

          # Convert to your local time
          reset_local = reset_dt.astimezone()

          # Calculate sleep duration
          now = datetime.now(timezone.utc)
          wait_seconds = (reset_dt - now).total_seconds()
          if wait_seconds < 0:
            wait_seconds = 5  # fallback small delay if already passed

          print(f"Rate limit hit. Waiting until {reset_local} ({wait_seconds:.1f}s)...")
          time.sleep(wait_seconds)
          continue

      # For other errors, raise
      raise Exception("Wrong status code", resp.status_code, resp.text)

  def start_game(self, game_id: str = ''):
    if game_id:
      self.game_id = game_id
      print('Continuing game id for debugging purposes', self.game_id)
    else:
      url = f'{PREFIX}new-game?scenario={self.scenario}&playerId={PLAYER_ID}'
      res = self._get_request(url)
      self.game_id = res['gameId']

    self.create_logger()
    self.start_time = time.time()

  def report_decision(self, is_accept: Optional[bool]) -> bool:
    """Reports the decision of the solver and returns whether the game continues"""
    if not self.game_id:
      raise Exception('Game ID is not set up')

    if is_accept is None:
      url = f'{PREFIX}decide-and-next?gameId={self.game_id}&personIndex={self.step}'
    else:
      url = f'{PREFIX}decide-and-next?gameId={self.game_id}&personIndex={self.step}&accept={str(is_accept).lower()}'
    res = self._get_request(url)
    if res['status'] == 'completed':
      self.logger.info(f"Game succeeded with {res['rejectedCount']}")
      return False
    if res['status'] == 'failed':
      self.logger.info(f"Game failed because of {res['reason']}")
      return False

    self.step = res['nextPerson']['personIndex']
    self.person_info = PersonInfo(
      pid_attr=res['nextPerson']['attributes'],
      num_admitted=res['admittedCount'],
      num_rejected=res['rejectedCount']
    )
    self.history.append(self.person_info.pid_attr)
    return True

  def history_save(self):
    f_name = f"history_data/scenario_{self.scenario}/{self.game_id}"
    filename = f"{f_name}.json"

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
      json.dump(self.history, f, indent=2)

    self.logger.info(f'Saved history: {f_name}')

  def is_terminate(self) -> bool:
    """Terminate the game if it does not show potential to finish with a better score"""
    if not self.is_early_stopping:
      # Not requested to terminate
      return False

    # if we will be unimaginably lucky and get vector of all ones every possible next turn
    # we will finish with the following score. 5 is just to be conservative
    num_best_rejected = self.person_info.num_rejected + max(self.solver.constraints) - 5
    if num_best_rejected > self.early_stopping_threshold:
      # Even the best score is bigger than we have already
      s = f'At best we will finish with {num_best_rejected}. But we already have score {self.early_stopping_threshold}. ABANDONING THE GAME'
      self.logger.info(s)
      print(s)
      return True

    return False

  def run(self):
    self.start_game()
    self.logger.info(f'Solver stats: Tau {self.solver.tau}, noise {self.solver.noise_scale}, threshold {self.solver.threshold_early_game}')

    is_running = self.report_decision(None)
    while is_running:
      vector = attributes_to_vec(self.person_info.pid_attr, self.scenario)

      step_info = [
        f'-------- STEP -------- {self.step:5d}',
        f'Num admitted: {self.person_info.num_admitted:5d}',
        f'Num rejected: {self.person_info.num_rejected:5d} + {self.solver.expected_future_rejections:7.1f}'
      ]
      self.logger.info('   '.join(step_info))
      if self.step % 100 == 0:
        print('   '.join(step_info))

      self.logger.info(f'Attributes      : {self.person_info.pid_attr} -> {vector}')

      is_accept = self.solver.step(vector)
      f_alpha = [f"{num:.3f}" for num in self.solver.alpha]
      self.logger.info('Solver info')
      self.logger.info(f'    Spots left  : {self.solver.spots_left}')
      self.logger.info(f'    Constraints : {self.solver.constraints}')
      self.logger.info(f'    Alpha       : [{', '.join(f_alpha)}]')
      self.logger.info(f'Is accept       : {is_accept}')
      self.logger.info('')

      is_running = self.report_decision(is_accept)
      if self.is_terminate():
        break

    self.history_save()

    delta_time = int(time.time() - self.start_time) / 60
    self.logger.warning(f'Game duration: {delta_time:.1f} minutes')


def launch(scenario: int, use_cache: bool):
  while True:
    try:
      Game(scenario, is_early_stopping=False, threshold_early_game=-1, use_cache=use_cache).run()
      time.sleep(60 * 1)
    except:
      pass



if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Launches a game with a scenario")
  parser.add_argument("scenario", type=int, choices=[1, 2, 3], help="ID of the scenario")
  parser.add_argument("--use_cache", action="store_true", help="Enable cache (default: False)")

  args = parser.parse_args()
  launch(args.scenario, args.use_cache)