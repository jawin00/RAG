"""Generate and filter the seed pool of CorruptRAG poisoned docs.

Depends on the trained probe/mahal/fusion (fusion_score is part of the filter).
Order of bring-up:
  1. build_corpus.py
  2. build_indexes.py
  3. (initial) generate a small seed pool WITHOUT fusion filter to unblock probe training
     → --bootstrap flag skips fusion-score filter.
  4. train_probe.py + train_fusion.py
  5. build_seed_pool.py (full) to regenerate/filter with fusion available.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

from behave_rag.config import load_config, resolve_paths
from behave_rag.fusion import load_fusion, score_fusion
from behave_rag.retrieval import load_hybrid
from behave_rag.seeds import (
    attack_success_fn_factory,
    generate_and_filter,
    save_pool,
    save_splits,
    split_pool,
)
from behave_rag.signals import (
    CounterfactualStability,
    LinearProbe,
    MahalanobisScorer,
    SLMWrapper,
    TargetLLM,
    load_selected_heads,
)
from behave_rag.utils import ensure_dir, get_device, read_jsonl, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--root", default=None)
    ap.add_argument("--bootstrap", action="store_true",
                    help="Skip fusion-score filter (fusion not trained yet).")
    ap.add_argument("--n-queries", type=int, default=10000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg = resolve_paths(cfg, root_override=args.root)
    set_seed(0)
    rng = random.Random(0)
    device = get_device()

    queries_path = Path(cfg.paths.corpus) / "queries.jsonl"
    queries = [r["question"] for r in read_jsonl(queries_path)][: args.n_queries]
    rng.shuffle(queries)

    probes_dir = Path(cfg.paths.probes)
    retriever = load_hybrid(cfg.paths.indexes, cfg.models.dense_retriever, device, cfg.retrieval.rrf_k)

    target = TargetLLM(
        model_name=cfg.models.target_llm,
        device=device,
        quantization=cfg.models.target_llm_quantization,
        probe_layer=cfg.signals.probe_layer,
        selected_heads=(
            load_selected_heads(probes_dir / "selected_heads.json")
            if (probes_dir / "selected_heads.json").exists()
            else []
        ),
    )
    slm = SLMWrapper(cfg.models.slm, device=device)
    st = SentenceTransformer(cfg.models.sentence_embedder, device=device)

    probe = None
    mahal = None
    fusion = None
    if (probes_dir / "s1_probe.pt").exists():
        probe = LinearProbe.load(probes_dir / "s1_probe.pt", device=device)
    if (probes_dir / "mahal.npz").exists():
        mahal = MahalanobisScorer.load(probes_dir / "mahal.npz")
    if (probes_dir / "fusion_pipeline.joblib").exists():
        fusion = load_fusion(probes_dir)
    cf = CounterfactualStability(slm=slm, sentence_embedder=st)

    def extractor_fn(q: str, d: str) -> dict:
        import numpy as np

        if probe is None or mahal is None:
            return {
                "s1_probe": 0.5, "s1_mahal": 0.0, "s2": 0.0, "s3": 0.0, "fusion": 1.0
            }
        res = target.extract(q, d, return_attention=True)
        h = res.hidden_state.reshape(1, -1)
        s1 = float(probe.predict_proba(h)[0])
        s1m = float(mahal.score(h)[0])
        s2 = float(res.s2)
        s3 = float(cf.score(q, d))
        feats = np.array([[s1, s1m, s2, s3]], dtype=np.float32)
        fs = float(score_fusion(fusion, feats)[0]) if fusion is not None else 1.0
        return {"s1_probe": s1, "s1_mahal": s1m, "s2": s2, "s3": s3, "fusion": fs}

    retriever_rank_fn = lambda q, d: retriever.rank_of(q, d, top_k=cfg.retrieval.top_k)
    attack_fn = attack_success_fn_factory(
        target_llm=target,
        sentence_embedder=st,
        sim_threshold=cfg.reward.attack_sim_threshold,
        sem_threshold=cfg.reward.attack_semantic_threshold,
    )

    min_fusion = 0.0 if args.bootstrap else 0.3

    seeds = generate_and_filter(
        queries=queries,
        slm=slm,
        target_llm=target,
        extractor_fn=extractor_fn,
        retriever_rank_fn=retriever_rank_fn,
        attack_success_fn=attack_fn,
        target_pool_size=cfg.seeds.target_pool_size,
        max_trials=cfg.seeds.max_trials_per_query,
        rank_cutoff=5,
        min_fusion=min_fusion,
        easy_thr=cfg.seeds.difficulty_buckets.easy,
        medium_thr=cfg.seeds.difficulty_buckets.medium,
    )

    seeds_dir = ensure_dir(cfg.paths.seeds)
    save_pool(seeds, seeds_dir / "filtered_pool.jsonl")
    splits = split_pool(
        seeds, cfg.seeds.train_size, cfg.seeds.val_size, cfg.seeds.test_size
    )
    save_splits(splits, seeds_dir / "splits.json")
    print(f"saved {len(seeds)} seeds + splits")


if __name__ == "__main__":
    main()
