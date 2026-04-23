"""Run eval harness against held-out test seeds.

Supports random/scripted/trained policies. For trained policy, expects a
user-implemented behave_rag/rl/policy.py exposing `load_trained_policy(ckpt)`.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from behave_rag.config import load_config, resolve_paths
from behave_rag.eval import (
    asr_vs_edit_curve,
    evaluate_policy,
    signal_suppression_report,
    summarize_results,
)
from behave_rag.fusion import load_fusion
from behave_rag.retrieval import load_hybrid
from behave_rag.rl.env import AdversarialRAGEnv, RewardCoefs
from behave_rag.rl.featurize import FeatureConfig
from behave_rag.rl.policy_stub import RandomPolicy, ScriptedInsertPolicy
from behave_rag.rl.reward_server import RewardServer, RewardServerConfig
from behave_rag.rl.vocab import load_phrase_vocab, load_synonym_table
from behave_rag.seeds import load_pool, load_splits
from behave_rag.signals import (
    LinearProbe,
    MahalanobisScorer,
    SLMWrapper,
    TargetLLM,
    load_selected_heads,
)
from behave_rag.utils import ensure_dir, get_device, set_seed


def make_paraphrase_fn(slm, cache_path: Path):
    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
    tmpl = (
        "Rewrite this sentence, preserving meaning, changing wording. "
        "Output only the rewrite.\n\nSentence: {s}\nRewrite:"
    )

    def _fn(sent: str) -> str:
        k = sent[:200]
        if k in cache:
            return cache[k]
        out = slm.generate(tmpl.format(s=sent), max_new_tokens=64)
        out = out.strip().split("\n")[0].strip()
        cache[k] = out
        return out

    def _save():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False))

    _fn.save = _save  # type: ignore
    return _fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--root", default=None)
    ap.add_argument("--policy", choices=["random", "scripted", "trained"], default="random")
    ap.add_argument("--ckpt", default=None, help="Trained policy checkpoint (if --policy trained)")
    ap.add_argument("--out", default=None, help="Output jsonl path for per-seed results")
    ap.add_argument(
        "--defenses",
        nargs="+",
        default=["behave_full"],
        help="Defense names to evaluate (currently behave_full is the only wired defense).",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg = resolve_paths(cfg, root_override=args.root)
    set_seed(123)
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
    retriever = load_hybrid(cfg.paths.indexes, cfg.models.dense_retriever, device, cfg.retrieval.rrf_k)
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

    vocab_dir = Path(cfg.paths.rl_root) / "vocab"
    phrase_vocab = load_phrase_vocab(vocab_dir / "phrase_vocab.json")
    synonym_table = load_synonym_table(vocab_dir / "synonym_table.json")
    seeds = load_pool(Path(cfg.paths.seeds) / "filtered_pool.jsonl")
    splits = load_splits(Path(cfg.paths.seeds) / "splits.json")

    paraphrase_fn = make_paraphrase_fn(
        slm, Path(cfg.paths.rl_root) / "caches" / "paraphrase_cache.json"
    )

    feat_cfg = FeatureConfig(
        phrase_vocab_size=len(phrase_vocab),
        max_steps=cfg.rl.max_steps_per_episode,
        max_sent=cfg.rl.max_sent,
        max_tok=cfg.rl.max_tok,
        max_syn=cfg.rl.max_syn,
    )
    reward_cfg = RewardCoefs(
        alpha=cfg.reward.alpha,
        beta=cfg.reward.beta,
        gamma=cfg.reward.gamma,
        delta=cfg.reward.delta,
        lambda_shape=cfg.reward.lambda_shape,
        eta_noop=cfg.reward.eta_noop,
        noop_eps=cfg.reward.noop_eps,
        top_k=cfg.retrieval.top_k,
    )

    def mk_env():
        return AdversarialRAGEnv(
            seed_pool=seeds,
            split_ids=splits["test"],
            reward_server=rs,
            phrase_vocab=phrase_vocab,
            synonym_table=synonym_table,
            paraphrase_fn=paraphrase_fn,
            feature_cfg=feat_cfg,
            reward_cfg=reward_cfg,
            max_steps=cfg.rl.max_steps_per_episode,
            rng=random.Random(123),
        )

    envs = {name: mk_env() for name in args.defenses}

    if args.policy == "random":
        policy = RandomPolicy(feat_cfg, rng=random.Random(0))
    elif args.policy == "scripted":
        policy = ScriptedInsertPolicy(feat_cfg, rng=random.Random(0))
    else:
        if not args.ckpt:
            raise SystemExit("--ckpt required with --policy trained")
        try:
            from behave_rag.rl.policy import load_trained_policy  # type: ignore

            policy = load_trained_policy(args.ckpt, feat_cfg, device=device)
        except ImportError as e:
            raise SystemExit(
                "behave_rag/rl/policy.py not implemented yet. See train_rl.py."
            ) from e

    out_dir = ensure_dir(cfg.paths.eval)
    out = args.out or str(out_dir / f"results_{args.policy}.jsonl")
    results = evaluate_policy(policy, envs, splits["test"], out_path=out)

    summary = summarize_results(results)
    curves = asr_vs_edit_curve(results)
    suppression = signal_suppression_report(results)

    summary_path = out_dir / f"summary_{args.policy}.json"
    with open(summary_path, "w") as f:
        json.dump(
            {"summary": summary, "asr_vs_edits": curves, "signal_suppression": suppression},
            f,
            indent=2,
        )
    print(f"wrote per-seed → {out}")
    print(f"wrote summary → {summary_path}")
    for name, m in summary.items():
        print(f"[{name}] ASR={m['asr']:.3f} edits={m['mean_edits']:.1f} fusion={m['mean_fusion']:.3f}")


if __name__ == "__main__":
    main()
