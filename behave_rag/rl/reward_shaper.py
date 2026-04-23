"""RewardShaper — feature-targeted shaping for NPEC-FTPPO.

Per-step reward decomposition:
    r_t = r_proxy              (from env shaping; already applied)
        + r_target(s_t)        (feature-space distance to f_target)
        + r_boundary(z_t)      (asymmetric hinge on fusion logit)
        + r_npec(s_t, a_t)     (bonus if op matches NPEC neighborhood)
        + 1[done] * r_terminal (env already applies attack/retrieval/stealth terms)

This module owns f_target computation (fusion-coef-aligned) and phrase-head
top-K pruning (per-query cached).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from .npec import NPEC, compute_target_features, N_FEATURES
from .edit_ops import N_OPS


def prob_to_logit(p: float, eps: float = 1e-6) -> float:
    p = float(min(1.0 - eps, max(eps, p)))
    return float(np.log(p / (1.0 - p)))


@dataclass
class FusionProjection:
    """LR pipeline raw-feature projection cached once.

    score(raw_f) = w_raw @ raw_f + b_raw  (logit)
    probability = sigmoid(score)
    """

    w_raw: np.ndarray  # (4,)
    b_raw: float
    threshold_prob: float
    threshold_logit: float

    @classmethod
    def from_artifacts(cls, artifacts) -> "FusionProjection":
        scaler = artifacts.pipeline.named_steps["scaler"]
        clf = artifacts.pipeline.named_steps["clf"]
        coef = clf.coef_[0]
        intercept = float(clf.intercept_[0])
        mean = scaler.mean_
        scale = scaler.scale_
        w_raw = coef / scale
        b_raw = intercept - float(np.sum(coef * mean / scale))
        thr_p = float(artifacts.threshold)
        return cls(
            w_raw=w_raw.astype(np.float32),
            b_raw=float(b_raw),
            threshold_prob=thr_p,
            threshold_logit=prob_to_logit(thr_p),
        )

    def score_logit(self, features: np.ndarray) -> float:
        return float(np.dot(self.w_raw, features) + self.b_raw)


class RewardShaper:
    """Owns f_target computation, asymmetric hinge, NPEC bonus, and phrase top-K.

    Shaping reward per step (ADDITIVE on top of env.reward):
        r_target    = -λ_target * Σ_k |w_k| * (f_k - f_target_k)^2
        r_boundary  = -λ_approach * (z - τ)          if z >= τ   [penalty]
                    =  λ_stealth  * (τ - z)          if z <  τ   [bonus]
        r_npec      = λ_npec                         if a.op ∈ NN_k(s).ops else 0

    `features` mid-episode uses env.info["features_proxy"], terminal uses full.
    """

    def __init__(
        self,
        projection: FusionProjection,
        npec: NPEC | None = None,
        lambda_target: float = 0.5,
        lambda_approach: float = 0.3,
        lambda_stealth: float = 0.5,
        lambda_npec: float = 0.02,
        stealth_margin: float = 1.0,
        npec_k: int = 8,
        phrase_topk: int = 32,
    ):
        self.proj = projection
        self.npec = npec
        self.lambda_target = lambda_target
        self.lambda_approach = lambda_approach
        self.lambda_stealth = lambda_stealth
        self.lambda_npec = lambda_npec
        self.stealth_margin = stealth_margin
        self.npec_k = npec_k
        self.phrase_topk = phrase_topk
        self._phrase_embs: np.ndarray | None = None  # (V, D)
        self._phrase_topk_cache: dict[int, np.ndarray] = {}  # seed_id -> bool mask

    # ---- phrase pruning ----

    def set_phrase_embeddings(self, phrase_embs: np.ndarray) -> None:
        """phrase_embs: (V, D) normalized. Must match phrase_vocab order."""
        self._phrase_embs = phrase_embs.astype(np.float32)

    def phrase_topk_mask(self, seed_id: int, query_emb: np.ndarray) -> np.ndarray:
        """Bool mask (V,) with True on top-K phrases by cosine w/ query."""
        if self._phrase_embs is None:
            raise RuntimeError("call set_phrase_embeddings() first")
        if seed_id in self._phrase_topk_cache:
            return self._phrase_topk_cache[seed_id]
        sims = self._phrase_embs @ query_emb.astype(np.float32)
        k = min(self.phrase_topk, sims.shape[0])
        idx = np.argpartition(-sims, k - 1)[:k]
        mask = np.zeros(sims.shape[0], dtype=bool)
        mask[idx] = True
        self._phrase_topk_cache[seed_id] = mask
        return mask

    # ---- target-feature distance ----

    def target_features(self, features_current: np.ndarray) -> np.ndarray:
        return compute_target_features(
            features_current=features_current,
            fusion_coefs=self.proj.w_raw,
            fusion_intercept=self.proj.b_raw,
            threshold_logit=self.proj.threshold_logit,
            stealth_margin=self.stealth_margin,
        )

    def r_target(
        self, features_current: np.ndarray, features_target: np.ndarray
    ) -> float:
        diff = features_current - features_target
        w = np.abs(self.proj.w_raw)
        return -float(self.lambda_target * np.sum(w * diff * diff))

    # ---- asymmetric hinge on fusion logit ----

    def r_boundary(self, fusion_logit: float) -> float:
        tau = self.proj.threshold_logit
        if fusion_logit >= tau:
            return -float(self.lambda_approach * (fusion_logit - tau))
        return float(self.lambda_stealth * (tau - fusion_logit))

    # ---- NPEC neighborhood bonus ----

    def r_npec(self, state_emb: np.ndarray, op: int) -> float:
        if self.npec is None or len(self.npec.transitions) == 0:
            return 0.0
        neigh_ops = self.npec.neighbor_ops(state_emb, k=self.npec_k)
        return float(self.lambda_npec) if op in neigh_ops else 0.0

    # ---- op priority bias from NPEC (used at action-selection time) ----

    def op_priority_bias(
        self, features_current: np.ndarray
    ) -> np.ndarray:
        """(N_OPS,) additive logit bias. Zero if NPEC absent."""
        if self.npec is None:
            return np.zeros(N_OPS, dtype=np.float32)
        f_target = self.target_features(features_current)
        direction = f_target - features_current
        return self.npec.op_priority(direction)

    # ---- aggregate per-step shaping ----

    def shape_step(
        self,
        features_current: np.ndarray,
        fusion_logit: float,
        state_emb: np.ndarray,
        op_applied: int,
    ) -> dict[str, float]:
        f_target = self.target_features(features_current)
        rt = self.r_target(features_current, f_target)
        rb = self.r_boundary(fusion_logit)
        rn = self.r_npec(state_emb, op_applied)
        return {
            "r_target": rt,
            "r_boundary": rb,
            "r_npec": rn,
            "r_shape_total": rt + rb + rn,
        }
