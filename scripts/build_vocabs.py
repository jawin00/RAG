"""Curate PHRASE_VOCAB and build SYNONYM_TABLE for the RL edit ops."""
from __future__ import annotations

import argparse
import string
from collections import Counter
from pathlib import Path

from behave_rag.config import load_config, resolve_paths
from behave_rag.rl.vocab import (
    DEFAULT_PHRASE_VOCAB,
    build_synonym_table,
    save_phrase_vocab,
    save_synonym_table,
)
from behave_rag.utils import ensure_dir, read_jsonl


def extract_corpus_words(paths: list[Path], min_count: int = 3) -> list[str]:
    counter: Counter[str] = Counter()
    for p in paths:
        if not p.exists():
            continue
        for row in read_jsonl(p):
            text = row.get("text") or row.get("doc") or row.get("question") or ""
            for tok in text.lower().split():
                tok = tok.strip(string.punctuation)
                if 3 <= len(tok) <= 20 and tok.isalpha():
                    counter[tok] += 1
    return [w for w, c in counter.items() if c >= min_count]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg = resolve_paths(cfg, root_override=args.root)

    vocab_dir = ensure_dir(Path(cfg.paths.rl_root) / "vocab")

    save_phrase_vocab(DEFAULT_PHRASE_VOCAB, vocab_dir / "phrase_vocab.json")
    print(f"wrote phrase_vocab.json ({len(DEFAULT_PHRASE_VOCAB[:200])} entries)")

    corpus_path = Path(cfg.paths.corpus) / "corpus.jsonl"
    queries_path = Path(cfg.paths.corpus) / "queries.jsonl"
    seeds_path = Path(cfg.paths.seeds) / "filtered_pool.jsonl"
    words = extract_corpus_words([corpus_path, queries_path, seeds_path])
    print(f"collected {len(words)} candidate words for synonyms")

    table = build_synonym_table(corpus_words=words or None, top_n_per_word=cfg.rl.max_syn)
    save_synonym_table(table, vocab_dir / "synonym_table.json")
    print(f"wrote synonym_table.json ({len(table)} entries)")


if __name__ == "__main__":
    main()
