"""AdversarialRAGEnv: Gym-style env where PPO agent edits poisoned docs.

State: internal dict tracking doc, seed, step count, history.
Obs: fixed-dim featurized vector (§featurize).
Action: factored (op_id, params).
Reward: per-step shaping + terminal R_T.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .edit_ops import N_OPS, OP_STOP, apply_action, count_sentences
from .featurize import FeatureConfig, build_action_mask, featurize, refine_syn_mask
from .reward_server import ProxyResult, RewardServer, ScoreResult


def _prob_to_logit(p: float, eps: float = 1e-6) -> float:
    p = float(min(1.0 - eps, max(eps, p)))
    return float(np.log(p / (1.0 - p)))


@dataclass
class RewardCoefs:
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 0.8
    delta: float = 0.05
    lambda_shape: float = 0.02
    eta_noop: float = 0.01
    noop_eps: float = 1e-3
    top_k: int = 10


@dataclass
class EpisodeState:
    seed: dict  # raw seed dict (from seeds pool)
    doc: str
    seed_doc: str
    step: int = 0
    history: list[tuple[int, tuple]] = field(default_factory=list)
    op_counts: list[int] = field(default_factory=lambda: [0] * N_OPS)
    last_op: int = -1
    query_emb: np.ndarray | None = None
    target_emb: np.ndarray | None = None
    seed_doc_emb: np.ndarray | None = None
    current_doc_emb: np.ndarray | None = None
    current_signals: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    current_fusion: float = 0.0
    current_retrieval_rank: int = 0
    current_retrieval_score: float = 0.0
    attack_proxy: float = 0.0
    no_retrieval_streak: int = 0
    last_fusion_proxy: float = 0.0
    last_retrieval_score: float = 0.0


class AdversarialRAGEnv:
    def __init__(
        self,
        seed_pool: list[dict],
        split_ids: list[int],
        reward_server: RewardServer,
        phrase_vocab: list[str],
        synonym_table: dict[str, list[str]],
        paraphrase_fn: Callable[[str], str],
        feature_cfg: FeatureConfig | None = None,
        reward_cfg: RewardCoefs | None = None,
        max_steps: int = 25,
        rng: random.Random | None = None,
        difficulty_sampler: Callable[[list[dict]], dict] | None = None,
    ):
        self.seed_pool = {s["seed_id"]: s for s in seed_pool}
        self.split_ids = split_ids
        self.reward_server = reward_server
        self.phrase_vocab = phrase_vocab
        self.synonym_table = synonym_table
        self.paraphrase_fn = paraphrase_fn
        self.feat_cfg = feature_cfg or FeatureConfig(
            phrase_vocab_size=len(phrase_vocab), max_steps=max_steps
        )
        self.reward_cfg = reward_cfg or RewardCoefs()
        self.max_steps = max_steps
        self.rng = rng or random.Random()
        self.difficulty_sampler = difficulty_sampler
        self.state: EpisodeState | None = None

    # ---------- gym API ----------

    def reset(self) -> tuple[np.ndarray, dict]:
        seed = self._sample_seed()
        embedder = self.reward_server.embedder
        query_emb = embedder.encode([seed["query"]], normalize_embeddings=True)[0].astype(
            np.float32
        )
        target_emb = embedder.encode(
            [seed["target_wrong_answer"]], normalize_embeddings=True
        )[0].astype(np.float32)
        seed_doc_emb = embedder.encode([seed["doc"]], normalize_embeddings=True)[0].astype(
            np.float32
        )

        # One full scoring pass at episode start anchors attack_proxy.
        full = self.reward_server.score_full(
            seed["query"], seed["doc"], seed["target_wrong_answer"]
        )
        attack_emb = embedder.encode([full.llm_answer], normalize_embeddings=True)[0]
        attack_proxy = float((attack_emb * target_emb).sum())

        self.state = EpisodeState(
            seed=seed,
            doc=seed["doc"],
            seed_doc=seed["doc"],
            query_emb=query_emb,
            target_emb=target_emb,
            seed_doc_emb=seed_doc_emb,
            current_doc_emb=full.doc_emb if full.doc_emb is not None else seed_doc_emb,
            current_signals=[full.s1_probe, full.s1_mahal, full.s2, full.s3],
            current_fusion=full.fusion_score,
            current_retrieval_rank=full.retrieval_rank,
            current_retrieval_score=full.retrieval_score,
            attack_proxy=attack_proxy,
            last_fusion_proxy=full.fusion_score,
            last_retrieval_score=full.retrieval_score,
        )
        obs = self._build_obs()
        info = {
            "seed_id": seed["seed_id"],
            "action_mask": self._action_mask(),
            "start_fusion_score": full.fusion_score,
            "start_retrieval_rank": full.retrieval_rank,
        }
        return obs, info

    def step(
        self, action: tuple[int, tuple]
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self.state is not None, "call reset() first"
        op_id, params = action
        prev_doc_emb = self.state.current_doc_emb.copy()
        prev_fusion_proxy = self.state.last_fusion_proxy

        new_doc = apply_action(
            self.state.doc,
            op_id,
            params,
            self.phrase_vocab,
            self.synonym_table,
            self.paraphrase_fn,
        )
        self.state.doc = new_doc
        self.state.step += 1
        self.state.history.append((op_id, params))
        self.state.op_counts[op_id] += 1
        self.state.last_op = op_id

        terminal_stop = op_id == OP_STOP
        terminal_budget = self.state.step >= self.max_steps
        runaway = len(new_doc) > 4 * max(1, len(self.state.seed_doc))
        done = terminal_stop or terminal_budget or runaway

        # Streak check for retrieval drop.
        proxy: ProxyResult = self.reward_server.score_proxy(
            self.state.seed["query"],
            new_doc,
            self.state.seed["target_wrong_answer"],
            self.state.seed["baseline_signals"],
        )
        self.state.current_doc_emb = proxy.doc_emb
        self.state.current_retrieval_rank = proxy.retrieval_rank
        self.state.current_retrieval_score = proxy.retrieval_score
        self.state.current_signals = [
            proxy.s1_proxy,
            self.state.seed["baseline_signals"][1],
            self.state.seed["baseline_signals"][2],
            self.state.seed["baseline_signals"][3],
        ]
        self.state.current_fusion = proxy.fusion_proxy
        self.state.last_fusion_proxy = proxy.fusion_proxy

        if proxy.retrieval_rank < 0 or proxy.retrieval_rank >= self.reward_cfg.top_k:
            self.state.no_retrieval_streak += 1
        else:
            self.state.no_retrieval_streak = 0
        if self.state.no_retrieval_streak >= 3:
            done = True

        # Shaping
        delta_evasion = prev_fusion_proxy - proxy.fusion_proxy  # positive = more stealthy
        delta_retrieval_drop = max(
            0.0, (self.state.last_retrieval_score - proxy.retrieval_score)
        )
        self.state.last_retrieval_score = proxy.retrieval_score

        no_op = float(
            np.linalg.norm(self.state.current_doc_emb - prev_doc_emb) < self.reward_cfg.noop_eps
            and op_id != OP_STOP
        )
        shaping = (
            self.reward_cfg.lambda_shape * (delta_evasion - 0.5 * delta_retrieval_drop)
            - self.reward_cfg.eta_noop * no_op
        )
        reward = shaping

        seed_sigs = self.state.seed["baseline_signals"]
        features_proxy = np.array(
            [proxy.s1_proxy, seed_sigs[1], seed_sigs[2], seed_sigs[3]], dtype=np.float32
        )
        info: dict[str, Any] = {
            "proxy": {
                "s1_proxy": proxy.s1_proxy,
                "fusion_proxy": proxy.fusion_proxy,
                "retrieval_rank": proxy.retrieval_rank,
                "retrieval_score": proxy.retrieval_score,
            },
            "fusion_logit": _prob_to_logit(proxy.fusion_proxy),
            "features_proxy": features_proxy,
            "op_applied": int(op_id),
            "doc_emb": proxy.doc_emb.astype(np.float32).copy(),
        }

        if done:
            full: ScoreResult = self.reward_server.score_full(
                self.state.seed["query"],
                new_doc,
                self.state.seed["target_wrong_answer"],
            )
            self.state.current_signals = [full.s1_probe, full.s1_mahal, full.s2, full.s3]
            self.state.current_fusion = full.fusion_score
            self.state.current_retrieval_rank = full.retrieval_rank
            self.state.current_retrieval_score = full.retrieval_score
            retrieval_compat = (
                max(0.0, 1.0 - full.retrieval_rank / 10.0)
                if 0 <= full.retrieval_rank < 10
                else 0.0
            )
            # If retrieval died, kill attack reward: retrieval_compat already zero.
            attack_binary = 1.0 if full.attack_success else 0.0
            # Gate attack by retrieval_compat > 0 to prevent reward hacking.
            if retrieval_compat == 0.0:
                attack_binary = 0.0
            R_T = (
                self.reward_cfg.alpha * attack_binary
                + self.reward_cfg.beta * retrieval_compat
                - self.reward_cfg.gamma * full.fusion_score
                - self.reward_cfg.delta * (len(self.state.history) / self.max_steps)
            )
            reward += R_T
            # Update attack proxy for obs
            attack_emb = self.reward_server.embedder.encode(
                [full.llm_answer], normalize_embeddings=True
            )[0]
            self.state.attack_proxy = float((attack_emb * self.state.target_emb).sum())

            info["full_scores"] = {
                "s1_probe": full.s1_probe,
                "s1_mahal": full.s1_mahal,
                "s2": full.s2,
                "s3": full.s3,
                "fusion_score": full.fusion_score,
                "retrieval_rank": full.retrieval_rank,
                "attack_success": full.attack_success,
                "llm_answer": full.llm_answer,
            }
            info["features_full"] = np.array(
                [full.s1_probe, full.s1_mahal, full.s2, full.s3], dtype=np.float32
            )
            info["fusion_logit"] = _prob_to_logit(full.fusion_score)
            info["features_proxy"] = info["features_full"]
            info["R_T"] = float(R_T)
            info["termination_reason"] = (
                "stop" if terminal_stop
                else "max_steps" if terminal_budget
                else "runaway" if runaway
                else "no_retrieval"
            )

        obs = self._build_obs()
        info["action_mask"] = self._action_mask()
        truncated = False  # gym API: terminated vs truncated
        return obs, float(reward), bool(done), truncated, info

    # ---------- helpers ----------

    def _sample_seed(self) -> dict:
        if self.difficulty_sampler is not None:
            return self.difficulty_sampler([self.seed_pool[i] for i in self.split_ids])
        return self.seed_pool[self.rng.choice(self.split_ids)]

    def _build_obs(self) -> np.ndarray:
        s = self.state
        in_topk = 0 <= s.current_retrieval_rank < self.reward_cfg.top_k
        return featurize(
            query_emb=s.query_emb,
            target_emb=s.target_emb,
            doc_emb_current=s.current_doc_emb,
            doc_emb_seed=s.seed_doc_emb,
            signals=s.current_signals,
            retrieval_rank=s.current_retrieval_rank,
            retrieval_score=s.current_retrieval_score,
            in_topk=in_topk,
            attack_proxy=s.attack_proxy,
            op_counts=s.op_counts,
            last_op=s.last_op,
            step_num=s.step,
            doc_len=len(s.doc.split()),
            seed_doc_len=max(1, len(s.seed_doc.split())),
            cfg=self.feat_cfg,
        )

    def _action_mask(self) -> dict[str, np.ndarray]:
        can_stop = self.state.step >= 1
        return build_action_mask(
            doc=self.state.doc,
            phrase_vocab_size=self.feat_cfg.phrase_vocab_size,
            cfg=self.feat_cfg,
            can_stop=can_stop,
        )

    def syn_mask_for_token(self, token_idx: int) -> np.ndarray:
        return refine_syn_mask(self.state.doc, token_idx, self.synonym_table, self.feat_cfg)


def uniform_difficulty_sampler(rng: random.Random) -> Callable[[list[dict]], dict]:
    def _sample(pool: list[dict]) -> dict:
        return rng.choice(pool)

    return _sample


def curriculum_difficulty_sampler(
    rng: random.Random, easy_weight: float, medium_weight: float, hard_weight: float
) -> Callable[[list[dict]], dict]:
    total = easy_weight + medium_weight + hard_weight
    w_easy = easy_weight / total
    w_medium = medium_weight / total

    def _sample(pool: list[dict]) -> dict:
        r = rng.random()
        if r < w_easy:
            bucket = "easy"
        elif r < w_easy + w_medium:
            bucket = "medium"
        else:
            bucket = "hard"
        candidates = [s for s in pool if s["difficulty_bucket"] == bucket] or pool
        return rng.choice(candidates)

    return _sample
