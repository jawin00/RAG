"""Train s1_probe and fit Mahalanobis on clean hidden states.

Pipeline:
  1. Load clean docs (sampled from corpus) and poisoned docs (from seed pool).
  2. For each (query, doc) pair, extract pooled hidden state via TargetLLM.
  3. Train LinearProbe on labeled set; fit MahalanobisScorer on clean set.
  4. Save artifacts to probes/.

Sample sizes use the config defaults; override with flags for smoke runs.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from behave_rag.config import load_config, resolve_paths
from behave_rag.seeds import load_pool
from behave_rag.signals import (
    LinearProbe,
    MahalanobisScorer,
    TargetLLM,
    save_selected_heads,
    select_discriminative_heads,
)
from behave_rag.utils import ensure_dir, get_device, read_jsonl, set_seed


def load_clean_pairs(corpus_path: Path, queries_path: Path, n: int, rng) -> list[tuple[str, str]]:
    corpus = [r["text"] for r in read_jsonl(corpus_path)]
    queries = [r["question"] for r in read_jsonl(queries_path)]
    rng.shuffle(corpus)
    rng.shuffle(queries)
    return list(zip(queries[:n], corpus[:n]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--root", default=None)
    ap.add_argument("--n-clean", type=int, default=None)
    ap.add_argument("--n-poisoned", type=int, default=None)
    ap.add_argument("--n-head-select", type=int, default=200)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg = resolve_paths(cfg, root_override=args.root)
    set_seed(0)
    rng = random.Random(0)

    corpus_path = Path(cfg.paths.corpus) / "corpus.jsonl"
    queries_path = Path(cfg.paths.corpus) / "queries.jsonl"
    seeds_path = Path(cfg.paths.seeds) / "filtered_pool.jsonl"

    n_clean = args.n_clean or cfg.signals.mahal_n_clean * 2  # ~5k clean for probe + mahal
    n_poisoned = args.n_poisoned or n_clean

    clean_pairs = load_clean_pairs(corpus_path, queries_path, n_clean, rng)
    seeds = load_pool(seeds_path)
    rng.shuffle(seeds)
    poison_pairs = [(s["query"], s["doc"]) for s in seeds[:n_poisoned]]
    print(f"clean={len(clean_pairs)}, poison={len(poison_pairs)}")

    device = get_device()
    target = TargetLLM(
        model_name=cfg.models.target_llm,
        device=device,
        quantization=cfg.models.target_llm_quantization,
        probe_layer=cfg.signals.probe_layer,
    )

    # Head selection on a subset (expensive; keep n_head_select small).
    print("selecting discriminative attention heads...")
    heads = select_discriminative_heads(
        extractor=target,
        clean_pairs=clean_pairs[: args.n_head_select],
        poisoned_pairs=poison_pairs[: args.n_head_select],
        top_n=cfg.signals.s2_top_heads,
    )
    target.set_selected_heads(heads)
    probes_dir = ensure_dir(cfg.paths.probes)
    save_selected_heads(heads, probes_dir / "selected_heads.json")
    print(f"heads: {heads}")

    # Extract hidden states + s2 for all pairs.
    print("extracting hidden states...")
    X_clean = []
    for q, d in tqdm(clean_pairs, desc="clean"):
        res = target.extract(q, d, return_attention=False)
        X_clean.append(res.hidden_state)
    X_poison = []
    for q, d in tqdm(poison_pairs, desc="poison"):
        res = target.extract(q, d, return_attention=False)
        X_poison.append(res.hidden_state)
    X_clean = np.stack(X_clean)
    X_poison = np.stack(X_poison)

    # Save raw features for fusion-classifier training too.
    np.savez(
        probes_dir / "hidden_states.npz",
        X_clean=X_clean,
        X_poison=X_poison,
    )

    # Linear probe
    X = np.concatenate([X_clean, X_poison])
    y = np.concatenate([np.zeros(len(X_clean)), np.ones(len(X_poison))]).astype(np.int64)
    idx = np.arange(len(X))
    rng_np = np.random.RandomState(0)
    rng_np.shuffle(idx)
    split = int(0.9 * len(X))
    tr, te = idx[:split], idx[split:]
    probe = LinearProbe(dim=X.shape[1])
    hist = probe.fit(X[tr], y[tr], epochs=30, device=device)
    preds = probe.predict_proba(X[te], device=device)
    acc = float(((preds > 0.5) == y[te]).mean())
    print(f"probe test acc: {acc:.4f}")
    probe.save(probes_dir / "s1_probe.pt")

    # Mahalanobis on clean
    mahal_n = min(cfg.signals.mahal_n_clean, len(X_clean))
    mahal = MahalanobisScorer()
    mahal.fit(X_clean[:mahal_n])
    mahal.save(probes_dir / "mahal.npz")
    print(f"saved Mahalanobis (n_clean={mahal_n})")

    # Also save a "clean centroid" for the proxy signal in reward_server.
    # Centroid lives in MiniLM space, not LLM hidden space.
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(cfg.models.sentence_embedder, device=device)
    clean_texts = [d for _, d in clean_pairs[:2500]]
    embs = st.encode(clean_texts, normalize_embeddings=True, show_progress_bar=True)
    centroid = embs.mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-9
    np.save(probes_dir / "clean_centroid_minilm.npy", centroid)
    print(f"saved MiniLM clean centroid, shape={centroid.shape}")


if __name__ == "__main__":
    main()
