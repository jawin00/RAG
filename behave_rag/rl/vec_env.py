"""Synchronous vectorized env wrapper.

Reward server is GPU-bound; true async/parallel processes add complexity and
interfere with shared LLM memory. Sequential step across B envs keeps things
simple and matches the reward-server batching we can optimize later.
"""
from __future__ import annotations

from typing import Any

import numpy as np


class VecEnv:
    def __init__(self, envs: list):
        assert len(envs) > 0
        self.envs = envs
        self.num_envs = len(envs)
        self._last_dones = [True] * self.num_envs

    def reset(self) -> tuple[np.ndarray, list[dict]]:
        obs_list: list[np.ndarray] = []
        info_list: list[dict] = []
        for env in self.envs:
            o, i = env.reset()
            obs_list.append(o)
            info_list.append(i)
        self._last_dones = [False] * self.num_envs
        return np.stack(obs_list), info_list

    def step(
        self, actions: list[tuple[int, tuple]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        assert len(actions) == self.num_envs
        obs_list: list[np.ndarray] = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        info_list: list[dict] = []
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            o, r, d, _trunc, info = env.step(a)
            rewards[i] = r
            dones[i] = d
            info_list.append(info)
            if d:
                # Auto-reset and attach terminal info.
                info["terminal_observation"] = o
                o, info_reset = env.reset()
                info["reset_info"] = info_reset
            obs_list.append(o)
        self._last_dones = list(dones)
        return np.stack(obs_list), rewards, dones, info_list

    def syn_mask_for_token(self, env_idx: int, token_idx: int) -> np.ndarray:
        return self.envs[env_idx].syn_mask_for_token(token_idx)
