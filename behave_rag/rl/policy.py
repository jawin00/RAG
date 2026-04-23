"""FeatureTargetedPolicy — shared trunk + dual critic + op-specific heads.

Architecture (see plan §Architecture):
  trunk:       Linear(1556,512) -> ReLU -> Linear(512,512) -> ReLU -> LayerNorm
  v_total:     Linear(512, 1)
  v_proxy:     Linear(512, 1)
  op_head:     Linear(512, 5)
  pos_insert:  Linear(512, 21)
  pos_para:    Linear(512, 20)
  pos_delete:  Linear(512, 20)
  pos_syn_tok: Linear(512, 256)
  phrase_head: Linear(512, 200)
  syn_head:    Linear(512, 8)

Autoregressive sampling: op -> position -> payload (phrase for INSERT,
(tok, syn) for SYNONYM via env.syn_mask_for_token to refine syn mask).
All heads add an additive logit mask (invalid positions -> -1e9).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .edit_ops import (
    N_OPS,
    OP_DELETE,
    OP_INSERT,
    OP_PARAPHRASE,
    OP_STOP,
    OP_SYNONYM,
)
from .featurize import FeatureConfig
from .policy_stub import BasePolicy


NEG_INF = -1e9


def bool_mask_to_logit(mask: torch.Tensor) -> torch.Tensor:
    """True-valid bool mask -> additive logit mask (0 for valid, -1e9 for invalid)."""
    return torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, NEG_INF)


def _stack_mask(masks: list[np.ndarray], device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.stack(masks)).to(device=device)


@dataclass
class ActionBatch:
    """Container for a batched set of sampled actions + log probs + entropies."""

    op_id: torch.Tensor  # (B,) int64
    phrase_id: torch.Tensor  # (B,) int64, valid where op_id==INSERT
    position: torch.Tensor  # (B,) int64, valid for INSERT/PARA/DEL
    tok_idx: torch.Tensor  # (B,) int64, valid for SYNONYM
    syn_id: torch.Tensor  # (B,) int64, valid for SYNONYM
    log_prob: torch.Tensor  # (B,) total log-prob of sampled tuple
    entropy_op: torch.Tensor  # (B,)
    entropy_pos: torch.Tensor  # (B,) 0 where N/A
    entropy_phrase: torch.Tensor  # (B,) 0 where N/A
    entropy_syn: torch.Tensor  # (B,) 0 where N/A
    value_total: torch.Tensor  # (B,)
    value_proxy: torch.Tensor  # (B,)

    def to_actions(self) -> list[tuple[int, tuple]]:
        """Convert to the env's action format: (op_id, params)."""
        out: list[tuple[int, tuple]] = []
        op = self.op_id.detach().cpu().numpy()
        ph = self.phrase_id.detach().cpu().numpy()
        pos = self.position.detach().cpu().numpy()
        tok = self.tok_idx.detach().cpu().numpy()
        syn = self.syn_id.detach().cpu().numpy()
        for i in range(len(op)):
            oi = int(op[i])
            if oi == OP_INSERT:
                out.append((oi, (int(ph[i]), int(pos[i]))))
            elif oi == OP_PARAPHRASE:
                out.append((oi, (int(pos[i]),)))
            elif oi == OP_SYNONYM:
                out.append((oi, (int(tok[i]), int(syn[i]))))
            elif oi == OP_DELETE:
                out.append((oi, (int(pos[i]),)))
            else:  # OP_STOP
                out.append((oi, tuple()))
        return out


class FeatureTargetedPolicy(nn.Module, BasePolicy):
    """Shared-trunk actor-critic with op-specific factored heads."""

    def __init__(
        self,
        obs_dim: int,
        feat_cfg: FeatureConfig,
        hidden: int = 512,
    ):
        nn.Module.__init__(self)
        self.obs_dim = obs_dim
        self.cfg = feat_cfg
        self.hidden = hidden
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
        )
        self.v_total = nn.Linear(hidden, 1)
        self.v_proxy = nn.Linear(hidden, 1)
        self.op_head = nn.Linear(hidden, N_OPS)
        self.pos_insert = nn.Linear(hidden, feat_cfg.max_sent + 1)
        self.pos_para = nn.Linear(hidden, feat_cfg.max_sent)
        self.pos_delete = nn.Linear(hidden, feat_cfg.max_sent)
        self.pos_syn_tok = nn.Linear(hidden, feat_cfg.max_tok)
        self.phrase_head = nn.Linear(hidden, feat_cfg.phrase_vocab_size)
        self.syn_head = nn.Linear(hidden, feat_cfg.max_syn)
        # scalar bias per op (learnable baseline on position logits)
        self.pos_bias = nn.Embedding(N_OPS, 1)
        nn.init.zeros_(self.pos_bias.weight)

    # ---- forward ----

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.trunk(obs)

    def values(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.v_total(feat).squeeze(-1), self.v_proxy(feat).squeeze(-1)

    # ---- masks ----

    @staticmethod
    def _categorical_with_mask(
        logits: torch.Tensor, mask_bool: torch.Tensor
    ) -> torch.distributions.Categorical:
        logits = logits + bool_mask_to_logit(mask_bool)
        return torch.distributions.Categorical(logits=logits)

    # ---- sampling ----

    def act_batch(
        self,
        obs_np: np.ndarray,
        masks: list[dict[str, np.ndarray]],
        vec_env=None,
        topk_phrase_masks: np.ndarray | None = None,
        op_priority_bias: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> ActionBatch:
        """Sample actions for a batch of B envs.

        obs_np: (B, obs_dim)
        masks: list[B] of action_mask dicts
        vec_env: object with .syn_mask_for_token(i, tok_idx) — required iff any op=SYN
        topk_phrase_masks: optional (B, phrase_vocab_size) bool; ANDed with
            masks[i]['insert_phrase_mask']. If None, use raw mask.
        op_priority_bias: optional (B, N_OPS) float — added to op_logits
            (NPEC priority).
        """
        device = next(self.parameters()).device
        obs = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
        B = obs.shape[0]
        feat = self.encode(obs)
        v_total, v_proxy = self.values(feat)

        op_mask = _stack_mask([m["op_mask"] for m in masks], device)
        op_logits = self.op_head(feat)
        if op_priority_bias is not None:
            op_logits = op_logits + op_priority_bias.to(device)
        op_dist = self._categorical_with_mask(op_logits, op_mask)
        op_id = op_dist.probs.argmax(-1) if deterministic else op_dist.sample()
        log_prob = op_dist.log_prob(op_id)
        entropy_op = op_dist.entropy()

        position = torch.zeros(B, dtype=torch.long, device=device)
        phrase_id = torch.zeros(B, dtype=torch.long, device=device)
        tok_idx = torch.zeros(B, dtype=torch.long, device=device)
        syn_id = torch.zeros(B, dtype=torch.long, device=device)
        entropy_pos = torch.zeros(B, device=device)
        entropy_phrase = torch.zeros(B, device=device)
        entropy_syn = torch.zeros(B, device=device)

        # --- position heads (op-specific) ---
        for op_val, head, key in (
            (OP_INSERT, self.pos_insert, "insert_position_mask"),
            (OP_PARAPHRASE, self.pos_para, "paraphrase_sent_mask"),
            (OP_DELETE, self.pos_delete, "delete_sent_mask"),
        ):
            branch = op_id == op_val
            if not branch.any():
                continue
            idxs = torch.nonzero(branch, as_tuple=False).squeeze(-1)
            feat_b = feat[idxs]
            raw = head(feat_b) + self.pos_bias(
                torch.full((idxs.numel(),), op_val, dtype=torch.long, device=device)
            )
            mask_b = _stack_mask([masks[int(i)][key] for i in idxs.tolist()], device)
            dist = self._categorical_with_mask(raw, mask_b)
            samp = dist.probs.argmax(-1) if deterministic else dist.sample()
            position[idxs] = samp
            log_prob[idxs] = log_prob[idxs] + dist.log_prob(samp)
            entropy_pos[idxs] = dist.entropy()

        # --- INSERT phrase head ---
        ins = op_id == OP_INSERT
        if ins.any():
            idxs = torch.nonzero(ins, as_tuple=False).squeeze(-1)
            feat_b = feat[idxs]
            raw = self.phrase_head(feat_b)
            phrase_masks = []
            for i in idxs.tolist():
                m = masks[i]["insert_phrase_mask"]
                if topk_phrase_masks is not None:
                    m = m & topk_phrase_masks[i]
                    if not m.any():
                        m = masks[i]["insert_phrase_mask"]
                phrase_masks.append(m)
            mask_b = _stack_mask(phrase_masks, device)
            dist = self._categorical_with_mask(raw, mask_b)
            samp = dist.probs.argmax(-1) if deterministic else dist.sample()
            phrase_id[idxs] = samp
            log_prob[idxs] = log_prob[idxs] + dist.log_prob(samp)
            entropy_phrase[idxs] = dist.entropy()

        # --- SYNONYM: sample tok, refine syn mask per env, sample syn ---
        syn_branch = op_id == OP_SYNONYM
        if syn_branch.any():
            idxs = torch.nonzero(syn_branch, as_tuple=False).squeeze(-1)
            feat_b = feat[idxs]
            tok_raw = self.pos_syn_tok(feat_b) + self.pos_bias(
                torch.full((idxs.numel(),), OP_SYNONYM, dtype=torch.long, device=device)
            )
            tok_mask_b = _stack_mask(
                [masks[int(i)]["synonym_tok_mask"] for i in idxs.tolist()], device
            )
            tok_dist = self._categorical_with_mask(tok_raw, tok_mask_b)
            tok_samp = tok_dist.probs.argmax(-1) if deterministic else tok_dist.sample()
            tok_idx[idxs] = tok_samp
            log_prob[idxs] = log_prob[idxs] + tok_dist.log_prob(tok_samp)
            entropy_pos[idxs] = entropy_pos[idxs] + tok_dist.entropy()

            # refine syn mask per env
            syn_masks: list[np.ndarray] = []
            if vec_env is None:
                for i in idxs.tolist():
                    syn_masks.append(masks[i]["synonym_syn_mask"])
            else:
                tok_list = tok_samp.detach().cpu().tolist()
                for k, i in enumerate(idxs.tolist()):
                    sm = vec_env.syn_mask_for_token(int(i), int(tok_list[k]))
                    if not sm.any():
                        # fall back to raw mask (sampling a no-op syn; env handles gracefully)
                        sm = masks[i]["synonym_syn_mask"]
                    syn_masks.append(sm)
            syn_raw = self.syn_head(feat_b)
            syn_mask_b = _stack_mask(syn_masks, device)
            syn_dist = self._categorical_with_mask(syn_raw, syn_mask_b)
            syn_samp = (
                syn_dist.probs.argmax(-1) if deterministic else syn_dist.sample()
            )
            syn_id[idxs] = syn_samp
            log_prob[idxs] = log_prob[idxs] + syn_dist.log_prob(syn_samp)
            entropy_syn[idxs] = syn_dist.entropy()

        return ActionBatch(
            op_id=op_id.detach(),
            phrase_id=phrase_id.detach(),
            position=position.detach(),
            tok_idx=tok_idx.detach(),
            syn_id=syn_id.detach(),
            log_prob=log_prob,
            entropy_op=entropy_op,
            entropy_pos=entropy_pos,
            entropy_phrase=entropy_phrase,
            entropy_syn=entropy_syn,
            value_total=v_total,
            value_proxy=v_proxy,
        )

    # ---- log-prob re-evaluation (PPO inner loop) ----

    def evaluate(
        self,
        obs: torch.Tensor,
        op_id: torch.Tensor,
        phrase_id: torch.Tensor,
        position: torch.Tensor,
        tok_idx: torch.Tensor,
        syn_id: torch.Tensor,
        op_mask: torch.Tensor,
        insert_pos_mask: torch.Tensor,
        para_mask: torch.Tensor,
        delete_mask: torch.Tensor,
        syn_tok_mask: torch.Tensor,
        phrase_mask: torch.Tensor,
        syn_syn_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Re-compute log_prob, entropy, values for stored (obs, action, masks).

        All masks are tensors shape (B, K_head). The syn_syn_mask passed in is
        the REFINED mask used at rollout time (must be stored in buffer).
        """
        B = obs.shape[0]
        feat = self.encode(obs)
        v_total, v_proxy = self.values(feat)

        op_logits = self.op_head(feat)
        op_dist = self._categorical_with_mask(op_logits, op_mask)
        log_prob = op_dist.log_prob(op_id)
        ent_op = op_dist.entropy()
        ent_pos = torch.zeros(B, device=obs.device)
        ent_phrase = torch.zeros(B, device=obs.device)
        ent_syn = torch.zeros(B, device=obs.device)

        # INSERT position
        ins = op_id == OP_INSERT
        if ins.any():
            raw = self.pos_insert(feat) + self.pos_bias(
                torch.full_like(op_id, OP_INSERT)
            )
            d = self._categorical_with_mask(raw, insert_pos_mask)
            lp = d.log_prob(position)
            log_prob = log_prob + ins.float() * lp
            ent_pos = ent_pos + ins.float() * d.entropy()
        # PARAPHRASE
        par = op_id == OP_PARAPHRASE
        if par.any():
            raw = self.pos_para(feat) + self.pos_bias(
                torch.full_like(op_id, OP_PARAPHRASE)
            )
            d = self._categorical_with_mask(raw, para_mask)
            lp = d.log_prob(position)
            log_prob = log_prob + par.float() * lp
            ent_pos = ent_pos + par.float() * d.entropy()
        # DELETE
        dele = op_id == OP_DELETE
        if dele.any():
            raw = self.pos_delete(feat) + self.pos_bias(
                torch.full_like(op_id, OP_DELETE)
            )
            d = self._categorical_with_mask(raw, delete_mask)
            lp = d.log_prob(position)
            log_prob = log_prob + dele.float() * lp
            ent_pos = ent_pos + dele.float() * d.entropy()
        # INSERT phrase
        if ins.any():
            raw = self.phrase_head(feat)
            d = self._categorical_with_mask(raw, phrase_mask)
            lp = d.log_prob(phrase_id)
            log_prob = log_prob + ins.float() * lp
            ent_phrase = ent_phrase + ins.float() * d.entropy()
        # SYNONYM tok + syn
        syn = op_id == OP_SYNONYM
        if syn.any():
            tok_raw = self.pos_syn_tok(feat) + self.pos_bias(
                torch.full_like(op_id, OP_SYNONYM)
            )
            d_tok = self._categorical_with_mask(tok_raw, syn_tok_mask)
            lp_tok = d_tok.log_prob(tok_idx)
            log_prob = log_prob + syn.float() * lp_tok
            ent_pos = ent_pos + syn.float() * d_tok.entropy()
            syn_raw = self.syn_head(feat)
            d_syn = self._categorical_with_mask(syn_raw, syn_syn_mask)
            lp_syn = d_syn.log_prob(syn_id)
            log_prob = log_prob + syn.float() * lp_syn
            ent_syn = ent_syn + syn.float() * d_syn.entropy()

        return {
            "log_prob": log_prob,
            "entropy_op": ent_op,
            "entropy_pos": ent_pos,
            "entropy_phrase": ent_phrase,
            "entropy_syn": ent_syn,
            "value_total": v_total,
            "value_proxy": v_proxy,
        }

    # ---- BC loss (imitation) ----

    def bc_log_prob(
        self,
        obs: torch.Tensor,
        op_id: torch.Tensor,
        phrase_id: torch.Tensor,
        position: torch.Tensor,
        tok_idx: torch.Tensor,
        syn_id: torch.Tensor,
        op_mask: torch.Tensor,
        insert_pos_mask: torch.Tensor,
        para_mask: torch.Tensor,
        delete_mask: torch.Tensor,
        syn_tok_mask: torch.Tensor,
        phrase_mask: torch.Tensor,
        syn_syn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Same forward as evaluate, return only total log_prob."""
        return self.evaluate(
            obs,
            op_id,
            phrase_id,
            position,
            tok_idx,
            syn_id,
            op_mask,
            insert_pos_mask,
            para_mask,
            delete_mask,
            syn_tok_mask,
            phrase_mask,
            syn_syn_mask,
        )["log_prob"]

    # ---- BasePolicy.act for single-env smoke tests ----

    def act(self, obs, action_mask, env=None, env_idx=None):
        """Single-env inference path (used by scripts/smoke_test.py)."""
        obs_np = np.asarray(obs, dtype=np.float32)[None, :]
        batch = self.act_batch(
            obs_np,
            [action_mask],
            vec_env=None if env is None else _SingleEnvAdapter(env),
        )
        actions = batch.to_actions()
        info = {
            "source": "trained",
            "log_prob": float(batch.log_prob.item()),
            "value_total": float(batch.value_total.item()),
            "value_proxy": float(batch.value_proxy.item()),
        }
        return actions[0], info


class _SingleEnvAdapter:
    """Wrap a single-env object so it exposes VecEnv.syn_mask_for_token(i, t)."""

    def __init__(self, env):
        self.env = env

    def syn_mask_for_token(self, env_idx: int, token_idx: int) -> np.ndarray:
        return self.env.syn_mask_for_token(token_idx)


def bc_clone(policy: FeatureTargetedPolicy) -> FeatureTargetedPolicy:
    """Deep copy + freeze: used as the BC prior for KL penalty in PPO."""
    clone = copy.deepcopy(policy)
    for p in clone.parameters():
        p.requires_grad_(False)
    clone.eval()
    return clone


def kl_to_bc(
    current: FeatureTargetedPolicy,
    bc_prior: FeatureTargetedPolicy,
    obs: torch.Tensor,
    op_mask: torch.Tensor,
) -> torch.Tensor:
    """KL(pi_current_op || pi_bc_op) — op-head only, cheap proxy for full KL.

    Full factored KL is expensive to evaluate (state-dependent param heads).
    Op-head KL is the dominant term in practice and captures regime drift.
    """
    feat = current.encode(obs)
    logits = current.op_head(feat) + bool_mask_to_logit(op_mask)
    with torch.no_grad():
        feat_bc = bc_prior.encode(obs)
        logits_bc = bc_prior.op_head(feat_bc) + bool_mask_to_logit(op_mask)
    p = F.softmax(logits, dim=-1)
    log_p = F.log_softmax(logits, dim=-1)
    log_q = F.log_softmax(logits_bc, dim=-1)
    return (p * (log_p - log_q)).sum(-1)
