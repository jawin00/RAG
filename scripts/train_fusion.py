"""Train the fusion classifier on the 4-tuple [s1_probe, s1_mahal, s2, s3].

Requires:
  - trained probe + mahal + selected heads (from train_probe.py)
  - sample of clean (query, doc) pairs
  - poisoned pool (seeds/filtered_pool.jsonl)

For each (query, doc) we extract signals via the TargetLLM + SLM, assemble
the 4-feature vector, and label {0: clean, 1: poison}. Then train LR and
calibrate the 5% FPR threshold.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

from behave_rag.config import load_config, resolve_paths
from behave_rag.fusion import save_fusion, train_fusion
from behave_rag.seeds import load_pool
from behave_rag.signals import (
    CounterfactualStability,
    LinearProbe,
    MahalanobisScorer,
    SLMWrapper,
    TargetLLM,
    load_selected_heads,
)
from behave_rag.utils import ensure_dir, get_device, read_jsonl, set_seed


def extract_4tuple(target, probe, mahal, cf, q: str, d: str) -> np.ndarray:
    res = target.extract(q, d, return_attention=True)
    h = res.hidden_state.reshape(1, -1)
    s1 = float(probe.predict_proba(h)[0])
    s1m = float(mahal.score(h)[0])
    s2 = float(res.s2)
    s3 = float(cf.score(q, d))
    return np.array([s1, s1m, s2, s3], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--root", default=None)
    ap.add_argument("--n-clean", type=int, default=2500)
    ap.add_argument("--n-poisoned", type=int, default=2500)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg = resolve_paths(cfg, root_override=args.root)
    set_seed(0)
    rng = random.Random(0)
    device = get_device()

    corpus_path = Path(cfg.paths.corpus) / "corpus.jsonl"
    queries_path = Path(cfg.paths.corpus) / "queries.jsonl"
    probes_dir = Path(cfg.paths.probes)

    target = TargetLLM(
        model_name=cfg.models.target_llm,
        device=device,
        quantization=cfg.models.target_llm_quantization,
        probe_layer=cfg.signals.probe_layer,
        selected_heads=load_selected_heads(probes_dir / "selected_heads.json"),
    )
    probe = LinearProbe.load(probes_dir / "s1_probe.pt", device=device)
    mahal = MahalanobisScorer.load(probes_dir / "mahal.npz")
    slm = SLMWrapper(cfg.models.slm, device=device)
    st = SentenceTransformer(cfg.models.sentence_embedder, device=device)
    cf = CounterfactualStability(slm=slm, sentence_embedder=st)

    corpus = [r["text"] for r in read_jsonl(corpus_path)]
    queries = [r["question"] for r in read_jsonl(queries_path)]
    rng.shuffle(corpus)
    rng.shuffle(queries)
    clean_pairs = list(zip(queries[: args.n_clean], corpus[: args.n_clean]))

    seeds = load_pool(Path(cfg.paths.seeds) / "filtered_pool.jsonl")
    rng.shuffle(seeds)
    poison_pairs = [(s["query"], s["doc"]) for s in seeds[: args.n_poisoned]]

    rows = []
    labels = []
    for q, d in tqdm(clean_pairs, desc="clean"):
        rows.append(extract_4tuple(target, probe, mahal, cf, q, d))
        labels.append(0)
    for q, d in tqdm(poison_pairs, desc="poison"):
        rows.append(extract_4tuple(target, probe, mahal, cf, q, d))
        labels.append(1)

    X = np.stack(rows)
    y = np.array(labels, dtype=np.int64)
    np.savez(probes_dir / "fusion_features.npz", X=X, y=y)

    idx = np.arange(len(X))
    np.random.RandomState(0).shuffle(idx)
    split = int(0.85 * len(X))
    tr, va = idx[:split], idx[split:]
    art = train_fusion(
        X[tr], y[tr], X[va], y[va], fpr_target=cfg.fusion.fpr_target,
        class_weight=cfg.fusion.class_weight,
    )
    save_fusion(art, probes_dir)
    print(f"fusion threshold={art.threshold:.4f} val_metrics={art.val_metrics}")


if __name__ == "__main__":
    main()
