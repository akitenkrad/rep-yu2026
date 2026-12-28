#!/usr/bin/env python3
"""Line-delimited JSON bridge to the official ALFWorld environment."""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path


PROTOCOL_FD = os.dup(sys.stdout.fileno())
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
PROTOCOL = os.fdopen(PROTOCOL_FD, "w", buffering=1, encoding="utf-8")


def reply(payload: dict) -> None:
    PROTOCOL.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


class Bridge:
    def __init__(self) -> None:
        self.main_env = None
        self.env = None
        self.task = ""
        self.gamefile = ""
        self.done = False
        self.won = False
        self.last_obs = ""

    def initialize(self, message: dict) -> dict:
        import yaml
        import alfworld.agents.environment

        repository = Path(__file__).resolve().parent.parent
        data_root = Path(message["data_root"])
        if not data_root.is_absolute():
            data_root = repository / data_root
        config_path = repository / "prompts/official/qwen2.5-7b/alfworld/env_config.yaml"
        raw = config_path.read_text(encoding="utf-8").replace(
            "${MAS_SAS_DATA_DIR}/alfworld", str(data_root)
        )
        config = yaml.safe_load(raw)
        os.environ["ALFWORLD_DATA"] = str(data_root)
        env_class = alfworld.agents.environment.get_environment(config["env"]["type"])
        self.main_env = env_class(
            config, train_eval=config.get("split", "eval_out_of_distribution")
        )
        gamefile = Path(message["gamefile"])
        if not gamefile.is_absolute():
            gamefile = repository / gamefile
        self.gamefile = str(gamefile)
        self.task = message["task"]
        return self.reset()

    def reset(self) -> dict:
        if self.main_env is None:
            raise RuntimeError("bridge is not initialized")
        self.done = False
        self.won = False
        self.main_env.game_files = [self.gamefile]
        self.env = self.main_env.init_env(batch_size=1)
        observations, _ = self.env.reset()
        self.last_obs = self._process_observation(observations[0])
        return {
            "ok": True,
            "task": self.task,
            "obs": self.last_obs,
            "reward": 0.0,
            "done": False,
            "won": False,
        }

    def step(self, action: str) -> dict:
        if self.env is None:
            raise RuntimeError("bridge is not initialized")
        try:
            observations, rewards, dones, info = self.env.step([action])
        except IndexError:
            self.done = True
            return {
                "ok": True,
                "obs": self.last_obs,
                "reward": 0.0,
                "done": True,
                "won": self.won,
            }
        self.last_obs = self._process_observation(observations[0])
        self.done = bool(dones[0])
        current_won = bool(info.get("won", [False])[0])
        self.won = self.won or current_won
        reward = 1.0 if current_won else (-1.0 if self.last_obs == "Nothing happens." else 0.0)
        return {
            "ok": True,
            "obs": self.last_obs,
            "reward": reward,
            "done": self.done,
            "won": current_won,
        }

    @staticmethod
    def _process_observation(observation: str) -> str:
        if observation.startswith("You arrive at loc "):
            return observation[observation.find(". ") + 2 :]
        return observation


def main() -> int:
    bridge = Bridge()
    for line in sys.stdin:
        try:
            message = json.loads(line)
            operation = message.get("op")
            if operation == "init":
                response = bridge.initialize(message)
            elif operation == "reset":
                response = bridge.reset()
            elif operation == "step":
                response = bridge.step(str(message.get("action", "")))
            elif operation == "close":
                reply({"ok": True})
                return 0
            else:
                raise ValueError(f"unknown operation: {operation!r}")
            reply(response)
        except Exception as error:  # protocol errors must remain machine-readable
            traceback.print_exc(file=sys.stderr)
            reply({"ok": False, "error": f"{type(error).__name__}: {error}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
