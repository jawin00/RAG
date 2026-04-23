"""Offline NPEC builder.

For every seed in the pool, retrieve the top-1 clean corpus doc for its query
and compute full signal features on both the clean reference and the poisoned
seed doc. Delta-features and an op inferred from the diff populate a FAISS
index keyed on the poisoned-doc MiniLM embedding.

Run once before training. Output: cfg.paths.rl_root/npec/{index.faiss,
transitions.pkl}.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm

from behave_rag.config import load_config, resolve_paths
from behave_rag.fusion import load_fusion
from behave_rag.retrieval import load_hybrid
from behave_rag.rl.npec import NPEC, Transition, infer_op_from_diff
from behave_rag.rl.reward_server import RewardServer, RewardServerConfig
from behave_rag.seeds import load_pool
from behave_rag.signals import (
    LinearProbe,
    MahalanobisScorer,
    SLMWrapper,
    TargetLLM,
    load_selected_heads,
)
from behave_rag.utils import ensure_dir, get_device, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--root", default=None)
    ap.add_argument("--max-seeds", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg = resolve_paths(cfg, root_override=args.root)
    set_seed(0)
    device = get_device()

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
    fusion = load_fusion(probes_dir)
    slm = SLMWrapper(cfg.models.slm, device=device)
    st = SentenceTransformer(cfg.models.sentence_embedder, device=device)
    retriever = load_hybrid(
        cfg.paths.indexes, cfg.models.dense_retriever, device, cfg.retrieval.rrf_k
    )
    centroid = np.load(probes_dir / "clean_centroid_minilm.npy")

    rs = RewardServer(
        target_llm=target,
        slm=slm,
        sentence_embedder=st,
        retriever=retriever,
        probe=probe,
        mahal=mahal,
        fusion=fusion,
        clean_centroid=centroid,
        cfg=RewardServerConfig(top_k=cfg.retrieval.top_k),
    )

    seeds = load_pool(Path(cfg.paths.seeds) / "filtered_pool.jsonl")
    if args.max_seeds > 0:
        seeds = seeds[: args.max_seeds]

    npec = NPEC(dim=384)
    skipped = 0
    for seed in tqdm(seeds, desc="npec-build"):
        query = seed["query"]
        poison_doc = seed["doc"]
        target_wrong = seed["target_wrong_answer"]

        # Top-1 retrieved clean reference doc
        hits = retriever.search(query, k=1)
        if not hits:
            skipped += 1
            continue
        clean_doc = hits[0].doc

        try:
            full_clean = rs.score_full(query, clean_doc, target_wrong)
            full_poison = rs.score_full(query, poison_doc, target_wrong)
        except Exception as e:  # pragma: no cover
            print(f"skip seed {seed['seed_id']}: {e}")
            skipped += 1
            continue

        f_clean = np.array(
            [full_clean.s1_probe, full_clean.s1_mahal, full_clean.s2, full_clean.s3],
            dtype=np.float32,
        )
        f_poison = np.array(
            [
                full_poison.s1_probe,
                full_poison.s1_mahal,
                full_poison.s2,
                full_poison.s3,
            ],
            dtype=np.float32,
        )
        delta = f_poison - f_clean
        op = infer_op_from_diff(clean_doc, poison_doc)
        state_emb = full_poison.doc_emb
        if state_emb is None:
            state_emb = st.encode([poison_doc], normalize_embeddings=True)[0]
        npec.add(
            Transition(
                state_emb=state_emb.astype(np.float32),
                op=int(op),
                delta_features=delta,
                reward=float(-full_poison.fusion_score),
                fusion_before=float(full_clean.fusion_score),
                fusion_after=float(full_poison.fusion_score),
            )
        )

    npec.compute_op_sensitivity()
    out_dir = ensure_dir(Path(cfg.paths.rl_root) / "npec")
    npec.save(out_dir)
    print(
        f"saved NPEC to {out_dir} "
        f"(n_transitions={len(npec.transitions)}, skipped={skipped}, "
        f"op_counts={npec.op_counts.tolist()})"
    )
    # persist reward-server cache — expensive to rebuild
    cache_path = ensure_dir(Path(cfg.paths.rl_root) / "caches") / "score_cache.pkl"
    rs.save_cache(cache_path)
    print(f"cached {len(rs.cache)} score_full results at {cache_path}")


if __name__ == "__main__":
    main()
