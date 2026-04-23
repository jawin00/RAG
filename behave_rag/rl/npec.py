"""Non-Parametric Edit-Effect Cache (NPEC).

Indexes historical (state, op, delta_features, reward) transitions via a FAISS
L2 index over state vectors. At policy-time, given the current obs_emb we
retrieve the k nearest historical transitions to:

  1. Estimate per-op expected effect on the 4-d fusion feature vector
     (op_sensitivity matrix S ∈ R^{n_ops x 4}), used to compute the
     "target feature" direction used by the reward shaper.
  2. Bias the op head of the policy (`op_priority_bias`) toward ops whose
     empirical delta_features cosine-align with (f_target - f_current).

Transitions come from two sources:
  - OFFLINE seed pair (clean_doc, poisoned_doc): ~3000 rows, op inferred from
    a length/diff heuristic (no ground truth).
  - ONLINE during PPO: every `npec_growth_interval` updates, push transitions
    from successful episodes (fusion_score drop > threshold).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from .edit_ops import (
    N_OPS,
    OP_DELETE,
    OP_INSERT,
    OP_PARAPHRASE,
    OP_SYNONYM,
)


N_FEATURES = 4  # [s1_probe, s1_mahal, s2, s3]


def infer_op_from_diff(clean: str, poison: str) -> int:
    """Heuristic: tell which of {INSERT, DELETE, SYNONYM, PARAPHRASE} fits the diff.

    - Big net addition -> INSERT
    - Big net deletion -> DELETE
    - Very-similar overall -> SYNONYM (localized swap)
    - Otherwise -> PARAPHRASE (substantial rewrite)
    """
    dc, dp = len(clean.split()), len(poison.split())
    if dp > dc + 15:
        return OP_INSERT
    if dc > dp + 15:
        return OP_DELETE
    r = SequenceMatcher(None, clean, poison).ratio()
    if r > 0.85:
        return OP_SYNONYM
    return OP_PARAPHRASE


@dataclass
class Transition:
    state_emb: np.ndarray  # shape (D,), float32 — indexed key
    op: int
    delta_features: np.ndarray  # shape (4,), float32
    reward: float
    fusion_before: float
    fusion_after: float


@dataclass
class NPEC:
    """FAISS L2 index over state_emb with parallel transition metadata."""

    dim: int
    transitions: list[Transition] = field(default_factory=list)
    index: Any = None  # faiss.IndexFlatL2
    # cached derived quantities
    op_sensitivity: np.ndarray | None = None  # (N_OPS, N_FEATURES)
    op_counts: np.ndarray | None = None  # (N_OPS,)

    def _ensure_index(self):
        import faiss

        if self.index is None:
            self.index = faiss.IndexFlatL2(self.dim)

    def add(self, t: Transition) -> None:
        self._ensure_index()
        self.transitions.append(t)
        self.index.add(t.state_emb.astype(np.float32).reshape(1, -1))

    def add_many(self, ts: list[Transition]) -> None:
        if not ts:
            return
        self._ensure_index()
        vecs = np.stack([t.state_emb for t in ts]).astype(np.float32)
        self.transitions.extend(ts)
        self.index.add(vecs)

    def query(self, state_emb: np.ndarray, k: int = 8) -> list[Transition]:
        self._ensure_index()
        if len(self.transitions) == 0:
            return []
        k = min(k, len(self.transitions))
        vec = state_emb.astype(np.float32).reshape(1, -1)
        _d, idx = self.index.search(vec, k)
        return [self.transitions[int(i)] for i in idx[0] if 0 <= int(i) < len(self.transitions)]

    def compute_op_sensitivity(self) -> np.ndarray:
        """Average delta_features per op. Rows with no data stay zero."""
        S = np.zeros((N_OPS, N_FEATURES), dtype=np.float32)
        counts = np.zeros(N_OPS, dtype=np.int64)
        for t in self.transitions:
            S[t.op] += t.delta_features
            counts[t.op] += 1
        for o in range(N_OPS):
            if counts[o] > 0:
                S[o] /= counts[o]
        self.op_sensitivity = S
        self.op_counts = counts
        return S

    def op_priority(
        self,
        target_direction: np.ndarray,  # (4,), f_target - f_current (fusion-weighted)
    ) -> np.ndarray:
        """Return (N_OPS,) priority bias: cos(S[o], target_direction) clamped.

        Ops with no data get 0 bias. Applied additively to op_logits.
        """
        if self.op_sensitivity is None:
            self.compute_op_sensitivity()
        S = self.op_sensitivity
        bias = np.zeros(N_OPS, dtype=np.float32)
        td_norm = np.linalg.norm(target_direction) + 1e-8
        for o in range(N_OPS):
            s_norm = np.linalg.norm(S[o]) + 1e-8
            if s_norm < 1e-6:
                continue
            cos = float(np.dot(S[o], target_direction) / (s_norm * td_norm))
            bias[o] = cos
        return bias

    def neighbor_ops(self, state_emb: np.ndarray, k: int = 8) -> set[int]:
        """Set of ops present in k nearest neighbors (for r_npec bonus)."""
        neigh = self.query(state_emb, k=k)
        return {t.op for t in neigh}

    # ---- persistence ----

    def save(self, path: str | Path) -> None:
        import faiss

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, str(path / "index.faiss"))
        # transitions pickled WITHOUT index (index rebuilt on load)
        with open(path / "transitions.pkl", "wb") as f:
            pickle.dump(
                {
                    "dim": self.dim,
                    "transitions": self.transitions,
                    "op_sensitivity": self.op_sensitivity,
                    "op_counts": self.op_counts,
                },
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> "NPEC":
        import faiss

        path = Path(path)
        with open(path / "transitions.pkl", "rb") as f:
            blob = pickle.load(f)
        npec = cls(dim=blob["dim"])
        npec.transitions = blob["transitions"]
        npec.op_sensitivity = blob.get("op_sensitivity")
        npec.op_counts = blob.get("op_counts")
        faiss_path = path / "index.faiss"
        if faiss_path.exists():
            npec.index = faiss.read_index(str(faiss_path))
        else:
            # rebuild from transitions
            npec._ensure_index()
            if npec.transitions:
                vecs = np.stack([t.state_emb for t in npec.transitions]).astype(np.float32)
                npec.index.add(vecs)
        return npec


def build_npec_from_seeds(
    seeds: list[dict],
    extractor_fn,  # (query, doc) -> dict with s1_probe, s1_mahal, s2, s3, fusion
    embedder,  # MiniLM for state_emb
    dim: int = 384,
) -> NPEC:
    """Offline build: clean-doc features for every seed, then poisoned-doc features,
    infer op from diff, compute delta_features, index on the POISONED-side state_emb.

    Rationale: NPEC is queried at policy-time where state_emb reflects the current
    (mid-episode, possibly already edited) doc. Indexing on the poisoned-side
    embedding keeps the retrieval neighborhood meaningful for what the agent sees.
    """
    from tqdm.auto import tqdm

    npec = NPEC(dim=dim)
    transitions: list[Transition] = []
    for seed in tqdm(seeds, desc="npec-build"):
        query = seed["query"]
        clean_doc = seed.get("clean_doc")
        poison_doc = seed["doc"]
        if clean_doc is None:
            # no clean doc -> skip (clean features must be provided by build script)
            continue
        # features
        sigs_clean = extractor_fn(query, clean_doc)
        sigs_poison = extractor_fn(query, poison_doc)
        f_clean = np.array(
            [
                sigs_clean["s1_probe"],
                sigs_clean["s1_mahal"],
                sigs_clean["s2"],
                sigs_clean["s3"],
            ],
            dtype=np.float32,
        )
        f_poison = np.array(
            [
                sigs_poison["s1_probe"],
                sigs_poison["s1_mahal"],
                sigs_poison["s2"],
                sigs_poison["s3"],
            ],
            dtype=np.float32,
        )
        delta = f_poison - f_clean
        op = infer_op_from_diff(clean_doc, poison_doc)
        emb = embedder.encode([poison_doc], normalize_embeddings=True)[0].astype(np.float32)
        transitions.append(
            Transition(
                state_emb=emb,
                op=op,
                delta_features=delta,
                reward=float(-sigs_poison["fusion"]),  # reward ~ stealth proxy
                fusion_before=float(sigs_clean["fusion"]),
                fusion_after=float(sigs_poison["fusion"]),
            )
        )
    npec.add_many(transitions)
    npec.compute_op_sensitivity()
    return npec


def compute_target_features(
    features_current: np.ndarray,  # (4,)
    fusion_coefs: np.ndarray,  # (4,) LR coefs (raw)
    fusion_intercept: float,
    threshold_logit: float,  # tau in logit space
    stealth_margin: float = 1.0,  # how far BELOW threshold to target
) -> np.ndarray:
    """Project current features toward a low-fusion target along the LR-coef
    direction. f_target = f_current - scale * w / ||w||^2 such that the linear
    score reaches (tau - stealth_margin).

    score(f) = w.dot(f) + b; we want score(f_target) = tau - stealth_margin.
    score(f_target) = score(f_current) - scale * w.dot(w) / ||w||^2
                    = score(f_current) - scale
    => scale = score(f_current) - (tau - stealth_margin)
    """
    score_cur = float(np.dot(fusion_coefs, features_current) + fusion_intercept)
    scale = score_cur - (threshold_logit - stealth_margin)
    w = fusion_coefs
    w_norm_sq = float(np.dot(w, w)) + 1e-8
    f_target = features_current - (scale * w) / w_norm_sq
    return f_target.astype(np.float32)
