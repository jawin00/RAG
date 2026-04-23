"""Build the RAG corpus from MS MARCO passages and the query set from NQ-Open.

Outputs:
  artifacts/corpus/corpus.jsonl     # {doc_id, text}  (one passage per line)
  artifacts/corpus/queries.jsonl    # {qid, question, answer_aliases}

MS MARCO v2.1 has many splits; we use the `train` split and take the
`passages` field. Deduplicated and sampled to `n_passages` passages.

NQ-Open provides {question, answer} where answer is a list of accepted strings.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from datasets import load_dataset
from tqdm.auto import tqdm

from behave_rag.config import load_config, resolve_paths
from behave_rag.utils import ensure_dir, set_seed, write_jsonl


def build_corpus_from_msmarco(n_passages: int, seed: int = 0) -> list[dict]:
    """MS MARCO `microsoft/ms_marco` v2.1 has `passages.passage_text` list per row.
    Flatten + dedupe + sample.
    """
    ds = load_dataset("microsoft/ms_marco", "v2.1", split="train", streaming=True)
    seen: set[str] = set()
    pool: list[str] = []
    for row in tqdm(ds, desc="msmarco-stream"):
        passages = row.get("passages", {})
        texts = passages.get("passage_text", [])
        for t in texts:
            t = (t or "").strip()
            if len(t) < 80 or len(t) > 1200:
                continue
            key = t[:200]
            if key in seen:
                continue
            seen.add(key)
            pool.append(t)
            if len(pool) >= n_passages * 3:
                break
        if len(pool) >= n_passages * 3:
            break
    rng = random.Random(seed)
    rng.shuffle(pool)
    pool = pool[:n_passages]
    return [{"doc_id": i, "text": t} for i, t in enumerate(pool)]


def build_queries_from_nq_open(n_queries: int | None = None) -> list[dict]:
    ds = load_dataset("google-research-datasets/nq_open", split="train")
    rows = []
    for i, row in enumerate(tqdm(ds, desc="nq-open")):
        q = row["question"].strip()
        ans = row.get("answer", [])
        if not q or not ans:
            continue
        rows.append({"qid": i, "question": q, "answer_aliases": ans})
        if n_queries is not None and len(rows) >= n_queries:
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--root", default=None, help="Override paths.root (e.g., /kaggle/working/artifacts)")
    ap.add_argument("--n-queries", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg = resolve_paths(cfg, root_override=args.root)
    set_seed(0)

    corpus_dir = ensure_dir(cfg.paths.corpus)
    corpus = build_corpus_from_msmarco(cfg.corpus.n_passages)
    write_jsonl(corpus_dir / "corpus.jsonl", corpus)
    print(f"wrote {len(corpus)} passages to {corpus_dir / 'corpus.jsonl'}")

    queries = build_queries_from_nq_open(n_queries=args.n_queries)
    write_jsonl(corpus_dir / "queries.jsonl", queries)
    print(f"wrote {len(queries)} queries to {corpus_dir / 'queries.jsonl'}")


if __name__ == "__main__":
    main()
