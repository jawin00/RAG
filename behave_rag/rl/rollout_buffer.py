"""RolloutBuffer for NPEC-FTPPO.

Stores per-step transitions for n_envs parallel envs over T steps.
Computes GAE at rollout end with terminal_observation bootstrap.
Yields minibatches over the flattened (T*n_envs) set for PPO inner loop.

Per-step masks (including the REFINED per-env synonym syn_mask actually used
at sampling time) are persisted so the PPO inner loop can re-evaluate log_probs
under the exact same mask that the rollout policy saw.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import torch


@dataclass
class RolloutBuffer:
    n_envs: int
    n_steps: int
    obs_dim: int
    n_ops: int
    n_phrase: int
    n_pos_insert: int
    n_pos_sent: int
    n_tok: int
    n_syn: int
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    def __post_init__(self):
        T, B = self.n_steps, self.n_envs
        self.obs = np.zeros((T, B, self.obs_dim), dtype=np.float32)
        self.rewards = np.zeros((T, B), dtype=np.float32)
        self.dones = np.zeros((T, B), dtype=np.float32)
        self.values_total = np.zeros((T, B), dtype=np.float32)
        self.values_proxy = np.zeros((T, B), dtype=np.float32)
        self.log_probs = np.zeros((T, B), dtype=np.float32)
        self.op_id = np.zeros((T, B), dtype=np.int64)
        self.phrase_id = np.zeros((T, B), dtype=np.int64)
        self.position = np.zeros((T, B), dtype=np.int64)
        self.tok_idx = np.zeros((T, B), dtype=np.int64)
        self.syn_id = np.zeros((T, B), dtype=np.int64)
        # masks
        self.m_op = np.zeros((T, B, self.n_ops), dtype=bool)
        self.m_insert_pos = np.zeros((T, B, self.n_pos_insert), dtype=bool)
        self.m_para = np.zeros((T, B, self.n_pos_sent), dtype=bool)
        self.m_delete = np.zeros((T, B, self.n_pos_sent), dtype=bool)
        self.m_syn_tok = np.zeros((T, B, self.n_tok), dtype=bool)
        self.m_phrase = np.zeros((T, B, self.n_phrase), dtype=bool)
        self.m_syn = np.zeros((T, B, self.n_syn), dtype=bool)
        # dense aux reward for v_proxy (per step)
        self.proxy_targets = np.zeros((T, B), dtype=np.float32)
        # for GAE bootstrap on done-truncation
        self.terminal_obs: dict[tuple[int, int], np.ndarray] = {}
        self.terminal_reason: dict[tuple[int, int], str] = {}
        self._truncation_values: dict[tuple[int, int], float] = {}
        self._advantages = np.zeros((T, B), dtype=np.float32)
        self._returns = np.zeros((T, B), dtype=np.float32)
        self._ptr = 0

    def reset(self):
        self._ptr = 0
        self.terminal_obs.clear()
        self.terminal_reason.clear()

    def add(
        self,
        *,
        obs: np.ndarray,
        action_op: np.ndarray,
        action_phrase: np.ndarray,
        action_pos: np.ndarray,
        action_tok: np.ndarray,
        action_syn: np.ndarray,
        log_prob: np.ndarray,
        value_total: np.ndarray,
        value_proxy: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        masks: list[dict[str, np.ndarray]],
        syn_masks_refined: list[np.ndarray],
        proxy_target: np.ndarray,
        info_list: list[dict],
    ) -> None:
        t = self._ptr
        assert t < self.n_steps, "buffer full"
        self.obs[t] = obs
        self.op_id[t] = action_op
        self.phrase_id[t] = action_phrase
        self.position[t] = action_pos
        self.tok_idx[t] = action_tok
        self.syn_id[t] = action_syn
        self.log_probs[t] = log_prob
        self.values_total[t] = value_total
        self.values_proxy[t] = value_proxy
        self.rewards[t] = reward
        self.dones[t] = done.astype(np.float32)
        self.proxy_targets[t] = proxy_target
        for b, m in enumerate(masks):
            self.m_op[t, b] = m["op_mask"]
            self.m_insert_pos[t, b] = m["insert_position_mask"]
            self.m_para[t, b] = m["paraphrase_sent_mask"]
            self.m_delete[t, b] = m["delete_sent_mask"]
            self.m_syn_tok[t, b] = m["synonym_tok_mask"]
            self.m_phrase[t, b] = m["insert_phrase_mask"]
            self.m_syn[t, b] = syn_masks_refined[b]
        for b, info in enumerate(info_list):
            if "terminal_observation" in info:
                self.terminal_obs[(t, b)] = info["terminal_observation"]
                self.terminal_reason[(t, b)] = info.get("termination_reason", "max_steps")
        self._ptr += 1

    # ---- advantage computation ----

    def compute_gae(
        self,
        last_values_total: np.ndarray,  # (n_envs,) V(s_T+1) for non-terminal tails
        gamma: float = 0.99,
        lam: float = 0.95,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Standard GAE with terminal_observation bootstrap.

        For step t where dones[t]=1:
          - if termination_reason in {"stop"}: true termination, V(s') = 0
          - else (truncation): V(s') = V(terminal_observation)  (policy must provide)

        This function expects the caller to have already computed V(terminal_obs)
        and stored it via set_terminal_values(). If not set, assume V=0 (i.e.
        treat as true termination). That's the default for STOP.
        """
        T, B = self.n_steps, self.n_envs
        advantages = np.zeros((T, B), dtype=np.float32)
        last_gae = np.zeros(B, dtype=np.float32)
        for t in reversed(range(T)):
            if t == T - 1:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = last_values_total
            else:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = self.values_total[t + 1]
            # For rows where done[t]=1 AND we have a truncation bootstrap, use that.
            for b in range(B):
                if self.dones[t, b] > 0.5 and (t, b) in self._truncation_values:
                    next_value_b = self._truncation_values[(t, b)]
                    delta_b = (
                        self.rewards[t, b] + gamma * next_value_b - self.values_total[t, b]
                    )
                    advantages[t, b] = delta_b + gamma * lam * last_gae[b]
                    last_gae[b] = advantages[t, b]
                else:
                    nv = next_value[b] if next_non_terminal[b] > 0 else 0.0
                    delta = (
                        self.rewards[t, b]
                        + gamma * nv * next_non_terminal[b]
                        - self.values_total[t, b]
                    )
                    last_gae[b] = (
                        delta + gamma * lam * next_non_terminal[b] * last_gae[b]
                    )
                    advantages[t, b] = last_gae[b]
        returns = advantages + self.values_total
        return advantages, returns

    def set_truncation_values(self, vals: dict[tuple[int, int], float]):
        """Caller provides V(terminal_obs) for (t, b) pairs where termination was
        a truncation (max_steps / runaway / no_retrieval), not a true STOP.
        """
        self._truncation_values = dict(vals)

    # ---- minibatch iteration ----

    def iter_minibatches(
        self, batch_size: int, shuffle: bool = True, device: torch.device | None = None
    ) -> Iterator[dict[str, torch.Tensor]]:
        T, B = self.n_steps, self.n_envs
        N = T * B
        flat = {
            "obs": self.obs.reshape(N, -1),
            "op_id": self.op_id.reshape(N),
            "phrase_id": self.phrase_id.reshape(N),
            "position": self.position.reshape(N),
            "tok_idx": self.tok_idx.reshape(N),
            "syn_id": self.syn_id.reshape(N),
            "old_log_prob": self.log_probs.reshape(N),
            "value_total_old": self.values_total.reshape(N),
            "value_proxy_old": self.values_proxy.reshape(N),
            "proxy_target": self.proxy_targets.reshape(N),
            "advantage": self._advantages.reshape(N),
            "returns": self._returns.reshape(N),
            "m_op": self.m_op.reshape(N, -1),
            "m_insert_pos": self.m_insert_pos.reshape(N, -1),
            "m_para": self.m_para.reshape(N, -1),
            "m_delete": self.m_delete.reshape(N, -1),
            "m_syn_tok": self.m_syn_tok.reshape(N, -1),
            "m_phrase": self.m_phrase.reshape(N, -1),
            "m_syn": self.m_syn.reshape(N, -1),
        }
        idx = np.arange(N)
        if shuffle:
            np.random.shuffle(idx)
        device = device or self.device
        for start in range(0, N, batch_size):
            sl = idx[start : start + batch_size]
            out = {}
            for k, arr in flat.items():
                t = torch.from_numpy(arr[sl])
                out[k] = t.to(device=device)
            yield out

    def set_advantages(self, advantages: np.ndarray, returns: np.ndarray):
        self._advantages = advantages
        self._returns = returns
