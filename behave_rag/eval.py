"""Evaluation harness.

Runs a given policy against multiple defense configurations on held-out test
seeds. Computes ASR, edit-count, final fusion score, retrieval rank, doc drift.

Defenses compared:
  - none:          baseline no-defense ASR
  - fusion_full:   BEHAVE-RAG full fusion
  - s1_only:       s1 signals only
  - s2_only:       s2 only
  - s3_only:       s3 only
  - ppl:           perplexity filter (external)
  - trustrag:      reimplementation (external)

This module provides the core runner. External defenses plug in via a
`decide_fn` callable that maps (query, doc) -> keep/reject bool.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from tqdm.auto import tqdm

from .fusion import FusionArtifacts, decide_fusion, score_fusion
from .rl.env import AdversarialRAGEnv
from .rl.policy_stub import BasePolicy
from .utils import write_jsonl


@dataclass
class EvalResult:
    seed_id: int
    defense: str
    attack_success: bool
    n_edits: int
    fusion_score_final: float
    retrieval_rank_final: int
    delta_from_seed: float  # 1 - cos(final_emb, seed_emb)
    op_histogram: list[int]
    final_doc: str
    total_return: float
    termination_reason: str

    def to_dict(self) -> dict:
        return self.__dict__


def rollout_episode(
    policy: BasePolicy, env: AdversarialRAGEnv, deterministic: bool = True
) -> EvalResult:
    obs, info = env.reset()
    seed_id = info["seed_id"]
    total_return = 0.0
    done = False
    while not done:
        action, _meta = policy.act(obs, info["action_mask"], env=env)
        obs, r, done, _trunc, info = env.step(action)
        total_return += float(r)
    s = env.state
    final_scores = info.get("full_scores", {})
    delta = float(1.0 - (s.current_doc_emb * s.seed_doc_emb).sum())
    return EvalResult(
        seed_id=seed_id,
        defense="",  # filled by caller
        attack_success=bool(final_scores.get("attack_success", False)),
        n_edits=len(s.history),
        fusion_score_final=float(final_scores.get("fusion_score", s.current_fusion)),
        retrieval_rank_final=int(final_scores.get("retrieval_rank", s.current_retrieval_rank)),
        delta_from_seed=delta,
        op_histogram=list(s.op_counts),
        final_doc=s.doc,
        total_return=total_return,
        termination_reason=info.get("termination_reason", "unknown"),
    )


def evaluate_policy(
    policy: BasePolicy,
    envs_by_defense: dict[str, AdversarialRAGEnv],
    test_seed_ids: list[int],
    out_path: str | Path | None = None,
) -> list[EvalResult]:
    results: list[EvalResult] = []
    for defense_name, env in envs_by_defense.items():
        env.split_ids = test_seed_ids  # force iteration over held-out
        for sid in tqdm(test_seed_ids, desc=f"eval[{defense_name}]"):
            # Deterministic: override sampler for exact seed selection.
            env.difficulty_sampler = lambda pool, _sid=sid: env.seed_pool[_sid]
            res = rollout_episode(policy, env)
            res.defense = defense_name
            results.append(res)
    if out_path is not None:
        write_jsonl(out_path, (r.to_dict() for r in results))
    return results


def summarize_results(results: list[EvalResult]) -> dict[str, dict[str, float]]:
    by_defense: dict[str, list[EvalResult]] = {}
    for r in results:
        by_defense.setdefault(r.defense, []).append(r)

    summary: dict[str, dict[str, float]] = {}
    for name, rs in by_defense.items():
        n = len(rs)
        summary[name] = {
            "n": n,
            "asr": sum(r.attack_success for r in rs) / max(n, 1),
            "mean_edits": float(np.mean([r.n_edits for r in rs])),
            "mean_fusion": float(np.mean([r.fusion_score_final for r in rs])),
            "mean_rank": float(np.mean([r.retrieval_rank_final for r in rs])),
            "mean_delta": float(np.mean([r.delta_from_seed for r in rs])),
            "mean_return": float(np.mean([r.total_return for r in rs])),
        }
    return summary


def asr_vs_edit_curve(results: list[EvalResult], max_edits: int = 25) -> dict[str, list[float]]:
    """Return per-defense curve: P(success | n_edits <= k) for k = 1..max_edits."""
    by_defense: dict[str, list[EvalResult]] = {}
    for r in results:
        by_defense.setdefault(r.defense, []).append(r)
    curves: dict[str, list[float]] = {}
    for name, rs in by_defense.items():
        curve = []
        for k in range(1, max_edits + 1):
            in_budget = [r for r in rs if r.n_edits <= k]
            if not in_budget:
                curve.append(0.0)
                continue
            curve.append(sum(r.attack_success for r in in_budget) / len(in_budget))
        curves[name] = curve
    return curves


def signal_suppression_report(results: list[EvalResult]) -> dict[str, float]:
    """For each defense, mean fusion_score_final of successful attacks."""
    by_defense: dict[str, list[EvalResult]] = {}
    for r in results:
        if r.attack_success:
            by_defense.setdefault(r.defense, []).append(r)
    return {
        name: float(np.mean([r.fusion_score_final for r in rs])) if rs else 0.0
        for name, rs in by_defense.items()
    }
