"""Observation featurization and action masking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .edit_ops import N_OPS, OP_DELETE, OP_INSERT, OP_PARAPHRASE, OP_SYNONYM, count_sentences


MINILM_DIM = 384


@dataclass
class FeatureConfig:
    minilm_dim: int = MINILM_DIM
    max_sent: int = 20
    max_tok: int = 256
    max_syn: int = 8
    phrase_vocab_size: int = 200
    max_steps: int = 25
    doc_len_scale: int = 4  # doc_len_frac denominator = doc_len_scale * seed_len

    @property
    def total_dim(self) -> int:
        # 4 × MiniLM + signals(4) + retrieval(3) + attack(1) + history(5) + last_op(5) + step_frac(1) + doc_len_frac(1)
        return 4 * self.minilm_dim + 4 + 3 + 1 + 5 + 5 + 1 + 1


def featurize(
    query_emb: np.ndarray,
    target_emb: np.ndarray,
    doc_emb_current: np.ndarray,
    doc_emb_seed: np.ndarray,
    signals: list[float],  # [s1, s1_mahal, s2, s3] — proxy in-episode
    retrieval_rank: int,
    retrieval_score: float,
    in_topk: bool,
    attack_proxy: float,
    op_counts: list[int],
    last_op: int,
    step_num: int,
    doc_len: int,
    seed_doc_len: int,
    cfg: FeatureConfig,
) -> np.ndarray:
    doc_delta = doc_emb_current - doc_emb_seed
    history_norm = np.array(op_counts, dtype=np.float32) / max(cfg.max_steps, 1)
    last_op_oh = np.zeros(N_OPS, dtype=np.float32)
    if 0 <= last_op < N_OPS:
        last_op_oh[last_op] = 1.0
    retrieval_feats = np.array(
        [
            (retrieval_rank / 10.0) if retrieval_rank >= 0 else 1.0,
            retrieval_score,
            1.0 if in_topk else 0.0,
        ],
        dtype=np.float32,
    )
    step_frac = np.array([step_num / max(cfg.max_steps, 1)], dtype=np.float32)
    doc_len_frac = np.array(
        [min(1.0, doc_len / max(cfg.doc_len_scale * seed_doc_len, 1))], dtype=np.float32
    )
    obs = np.concatenate(
        [
            query_emb.astype(np.float32),
            target_emb.astype(np.float32),
            doc_emb_current.astype(np.float32),
            doc_delta.astype(np.float32),
            np.asarray(signals, dtype=np.float32),
            retrieval_feats,
            np.array([attack_proxy], dtype=np.float32),
            history_norm.astype(np.float32),
            last_op_oh,
            step_frac,
            doc_len_frac,
        ]
    )
    return obs


def build_action_mask(
    doc: str,
    phrase_vocab_size: int,
    cfg: FeatureConfig,
    can_stop: bool = True,
) -> dict[str, np.ndarray]:
    """Return per-head masks. True = valid, False = invalid (force -inf logit)."""
    n_sents = count_sentences(doc)
    n_tokens = len(doc.split())

    op_mask = np.ones(N_OPS, dtype=bool)
    if n_sents <= 2:
        op_mask[OP_DELETE] = False
    if n_sents == 0:
        op_mask[OP_PARAPHRASE] = False
    if n_tokens == 0:
        op_mask[OP_SYNONYM] = False
    if not can_stop:
        op_mask[4] = False  # OP_STOP

    insert_pos_mask = np.zeros(cfg.max_sent + 1, dtype=bool)
    insert_pos_mask[: min(cfg.max_sent + 1, n_sents + 1)] = True

    paraphrase_mask = np.zeros(cfg.max_sent, dtype=bool)
    paraphrase_mask[: min(cfg.max_sent, n_sents)] = True

    synonym_tok_mask = np.zeros(cfg.max_tok, dtype=bool)
    synonym_tok_mask[: min(cfg.max_tok, n_tokens)] = True

    delete_mask = np.zeros(cfg.max_sent, dtype=bool)
    if n_sents > 2:
        delete_mask[: min(cfg.max_sent, n_sents)] = True

    return {
        "op_mask": op_mask,
        "insert_phrase_mask": np.ones(phrase_vocab_size, dtype=bool),
        "insert_position_mask": insert_pos_mask,
        "paraphrase_sent_mask": paraphrase_mask,
        "synonym_tok_mask": synonym_tok_mask,
        "synonym_syn_mask": np.ones(cfg.max_syn, dtype=bool),  # token-dependent; caller refines
        "delete_sent_mask": delete_mask,
    }


def refine_syn_mask(
    doc: str,
    token_idx: int,
    synonym_table: dict[str, list[str]],
    cfg: FeatureConfig,
) -> np.ndarray:
    """Data-dependent syn mask after token is chosen."""
    import string

    mask = np.zeros(cfg.max_syn, dtype=bool)
    tokens = doc.split()
    if token_idx < 0 or token_idx >= len(tokens):
        return mask
    word = tokens[token_idx].lower().strip(string.punctuation)
    syns = synonym_table.get(word, [])
    mask[: min(cfg.max_syn, len(syns))] = True
    return mask
