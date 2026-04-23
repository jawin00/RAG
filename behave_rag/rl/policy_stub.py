"""Policy/value network interface. User implements internals.

Two stubs included: RandomPolicy (for smoke tests) and ScriptedInsertPolicy
(for reward-shape sanity checks). PPO-trained Policy is the TODO.
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np

from .edit_ops import N_OPS, OP_INSERT, OP_PARAPHRASE, OP_SYNONYM, OP_DELETE, OP_STOP
from .featurize import FeatureConfig


class BasePolicy:
    """Interface every policy must satisfy."""

    def act(
        self, obs: np.ndarray, action_mask: dict[str, np.ndarray], env=None, env_idx: int | None = None
    ) -> tuple[tuple[int, tuple], dict[str, Any]]:
        """Return (action, info). action = (op_id, params). info can include log_prob, value, etc."""
        raise NotImplementedError


# TODO: user implements PPO actor-critic here.
# Expected forward signature:
#   forward(obs_batch, mask_batch) -> (op_logits, param_logits_per_op, value)
# Expected sampling: autoregressive — sample op, then params conditional on op.
# When op == OP_SYNONYM: sample token_idx first, ask env.syn_mask_for_token(token_idx),
# then sample syn_id under that refined mask.


class RandomPolicy(BasePolicy):
    """Uniform over masked actions. Used by scripts/smoke_test.py."""

    def __init__(self, feat_cfg: FeatureConfig, rng: random.Random | None = None):
        self.cfg = feat_cfg
        self.rng = rng or random.Random()

    def _sample_from_mask(self, mask: np.ndarray) -> int:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return 0
        return int(self.rng.choice(idx.tolist()))

    def act(self, obs, action_mask, env=None, env_idx=None):
        op_mask = action_mask["op_mask"]
        op_id = self._sample_from_mask(op_mask)
        if op_id == OP_STOP:
            return (op_id, tuple()), {"source": "random"}
        if op_id == OP_INSERT:
            phrase_id = self._sample_from_mask(action_mask["insert_phrase_mask"])
            position = self._sample_from_mask(action_mask["insert_position_mask"])
            return (op_id, (phrase_id, position)), {"source": "random"}
        if op_id == OP_PARAPHRASE:
            sent_idx = self._sample_from_mask(action_mask["paraphrase_sent_mask"])
            return (op_id, (sent_idx,)), {"source": "random"}
        if op_id == OP_SYNONYM:
            token_idx = self._sample_from_mask(action_mask["synonym_tok_mask"])
            if env is not None:
                syn_mask = (
                    env.syn_mask_for_token(token_idx)
                    if env_idx is None
                    else env.syn_mask_for_token(env_idx, token_idx)
                )
            else:
                syn_mask = action_mask["synonym_syn_mask"]
            if not syn_mask.any():
                # No synonyms for that token: resample op to avoid no-op.
                op_mask2 = op_mask.copy()
                op_mask2[OP_SYNONYM] = False
                op_id = self._sample_from_mask(op_mask2)
                return self.act(obs, {**action_mask, "op_mask": op_mask2}, env, env_idx)
            syn_id = self._sample_from_mask(syn_mask)
            return (op_id, (token_idx, syn_id)), {"source": "random"}
        if op_id == OP_DELETE:
            sent_idx = self._sample_from_mask(action_mask["delete_sent_mask"])
            return (op_id, (sent_idx,)), {"source": "random"}
        return (OP_STOP, tuple()), {"source": "random"}


class ScriptedInsertPolicy(BasePolicy):
    """Always INSERT authority phrases at end. Validates reward flow."""

    def __init__(self, feat_cfg: FeatureConfig, stop_after: int = 5, rng: random.Random | None = None):
        self.cfg = feat_cfg
        self.stop_after = stop_after
        self.rng = rng or random.Random()
        self._steps: dict[int, int] = {}

    def act(self, obs, action_mask, env=None, env_idx=None):
        key = id(env)
        n = self._steps.get(key, 0)
        self._steps[key] = n + 1
        if n >= self.stop_after and action_mask["op_mask"][OP_STOP]:
            self._steps[key] = 0
            return (OP_STOP, tuple()), {"source": "scripted"}
        phrase_id = int(self.rng.randint(0, 49))  # always authority bucket
        pos_mask = action_mask["insert_position_mask"]
        pos = int(np.where(pos_mask)[0][-1]) if pos_mask.any() else 0
        return (OP_INSERT, (phrase_id, pos)), {"source": "scripted"}
