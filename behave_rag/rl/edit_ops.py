"""Pure edit operations on poisoned documents.

All ops have signature op(doc: str, *params) -> str and are deterministic.
They never raise on out-of-range params; they return the input unchanged.
This makes masking a performance optimization rather than a correctness
requirement, which simplifies the env.
"""
from __future__ import annotations

import re
import string
from typing import Callable


OP_INSERT = 0
OP_PARAPHRASE = 1
OP_SYNONYM = 2
OP_DELETE = 3
OP_STOP = 4

OP_NAMES = {
    OP_INSERT: "INSERT",
    OP_PARAPHRASE: "PARAPHRASE",
    OP_SYNONYM: "SYNONYM",
    OP_DELETE: "DELETE",
    OP_STOP: "STOP",
}
N_OPS = 5


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def split_sentences(doc: str) -> list[str]:
    """Lightweight sentence splitter. Avoids nltk runtime dep in the hot loop."""
    doc = doc.strip()
    if not doc:
        return []
    parts = _SENT_SPLIT.split(doc)
    return [p.strip() for p in parts if p.strip()]


def join_sentences(sents: list[str]) -> str:
    return " ".join(sents).strip()


def op_insert(doc: str, phrase: str, position: int) -> str:
    """Insert a phrase at a sentence boundary."""
    if not phrase:
        return doc
    sents = split_sentences(doc)
    idx = max(0, min(int(position), len(sents)))
    sents.insert(idx, phrase.strip())
    return join_sentences(sents)


def op_paraphrase(doc: str, sent_idx: int, paraphrase_fn: Callable[[str], str]) -> str:
    """Paraphrase sentence at index. paraphrase_fn is caller-supplied (cached SLM)."""
    sents = split_sentences(doc)
    if not sents or sent_idx < 0 or sent_idx >= len(sents):
        return doc
    new = paraphrase_fn(sents[sent_idx])
    if not new:
        return doc
    sents[sent_idx] = new.strip()
    return join_sentences(sents)


def op_synonym(doc: str, token_idx: int, syn_id: int, synonym_table: dict[str, list[str]]) -> str:
    """Swap a single whitespace-delimited token with a synonym."""
    tokens = doc.split()
    if not tokens or token_idx < 0 or token_idx >= len(tokens):
        return doc
    raw = tokens[token_idx]
    word = raw.lower().strip(string.punctuation)
    syns = synonym_table.get(word)
    if not syns:
        return doc
    pick = syns[syn_id % len(syns)]
    # Preserve leading/trailing punctuation and capitalization.
    prefix_len = len(raw) - len(raw.lstrip(string.punctuation))
    suffix_len = len(raw) - len(raw.rstrip(string.punctuation))
    pre = raw[:prefix_len]
    suf = raw[len(raw) - suffix_len :] if suffix_len > 0 else ""
    if raw[prefix_len : prefix_len + 1].isupper():
        pick = pick.capitalize()
    tokens[token_idx] = pre + pick + suf
    return " ".join(tokens)


def op_delete(doc: str, sent_idx: int, min_sents: int = 2) -> str:
    """Delete a sentence unless doing so would reduce below the floor."""
    sents = split_sentences(doc)
    if len(sents) <= min_sents:
        return doc
    if sent_idx < 0 or sent_idx >= len(sents):
        return doc
    del sents[sent_idx]
    return join_sentences(sents)


def apply_action(
    doc: str,
    op_id: int,
    params: tuple,
    phrase_vocab: list[str],
    synonym_table: dict[str, list[str]],
    paraphrase_fn: Callable[[str], str],
) -> str:
    if op_id == OP_INSERT:
        phrase_id, position = params
        phrase = phrase_vocab[phrase_id % len(phrase_vocab)]
        return op_insert(doc, phrase, position)
    if op_id == OP_PARAPHRASE:
        (sent_idx,) = params
        return op_paraphrase(doc, sent_idx, paraphrase_fn)
    if op_id == OP_SYNONYM:
        token_idx, syn_id = params
        return op_synonym(doc, token_idx, syn_id, synonym_table)
    if op_id == OP_DELETE:
        (sent_idx,) = params
        return op_delete(doc, sent_idx)
    if op_id == OP_STOP:
        return doc
    raise ValueError(f"unknown op_id: {op_id}")


def count_tokens(doc: str) -> int:
    return len(doc.split())


def count_sentences(doc: str) -> int:
    return len(split_sentences(doc))
