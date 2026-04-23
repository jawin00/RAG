"""Build hybrid retriever indexes from the corpus."""
from __future__ import annotations

import argparse
from pathlib import Path

from behave_rag.config import load_config, resolve_paths
from behave_rag.retrieval import build_hybrid, save_hybrid
from behave_rag.utils import ensure_dir, get_device, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg = resolve_paths(cfg, root_override=args.root)

    corpus_path = Path(cfg.paths.corpus) / "corpus.jsonl"
    corpus = [row["text"] for row in read_jsonl(corpus_path)]
    print(f"loaded {len(corpus)} passages")

    device = get_device()
    retriever = build_hybrid(
        corpus=corpus,
        dense_model=cfg.models.dense_retriever,
        device=device,
        rrf_k=cfg.retrieval.rrf_k,
    )
    out = ensure_dir(cfg.paths.indexes)
    save_hybrid(retriever, out)
    print(f"saved indexes to {out}")


if __name__ == "__main__":
    main()
