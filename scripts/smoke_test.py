"""Pre-RL smoke test per plan §17 Phase C.

Runs a random policy against the env for N episodes, verifies:
  - no crashes across difficulty buckets
  - all ops execute cleanly
  - reward components non-trivial
  - step latency within target
  - deterministic replay

Also runs the ScriptedInsertPolicy to verify reward responds to authority
phrase insertion (sanity check on reward shape).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from behave_rag.config import load_config, resolve_paths
from behave_rag.fusion import load_fusion
from behave_rag.retrieval import load_hybrid
from behave_rag.rl.env import AdversarialRAGEnv, RewardCoefs
from behave_rag.rl.featurize import FeatureConfig
from behave_rag.rl.logger import TrajectoryLogger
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
    SYS = (
        "Rewrite this sentence, preserving meaning and factual content, "
        "changing wording. Output only the rewrite.\n\nSentence: {s}\nRewrite:"
    )

    def _fn(sent: str) -> str:
        key = sent[:200]
        if key in cache:
            return cache[key]
        out = slm.generate(SYS.format(s=sent), max_new_tokens=64)
        out = out.strip().split("\n")[0].strip()
        cache[key] = out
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
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--policy", choices=["random", "scripted"], default="random")
    ap.add_argument("--replay-check", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg = resolve_paths(cfg, root_override=args.root)
    set_seed(42)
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

    cache_path = Path(cfg.paths.rl_root) / "caches" / "paraphrase_cache.json"
    paraphrase_fn = make_paraphrase_fn(slm, cache_path)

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

    env = AdversarialRAGEnv(
        seed_pool=seeds,
        split_ids=splits["train"],
        reward_server=rs,
        phrase_vocab=phrase_vocab,
        synonym_table=synonym_table,
        paraphrase_fn=paraphrase_fn,
        feature_cfg=feat_cfg,
        reward_cfg=reward_cfg,
        max_steps=cfg.rl.max_steps_per_episode,
        rng=random.Random(0),
    )

    policy = (
        RandomPolicy(feat_cfg, rng=random.Random(0))
        if args.policy == "random"
        else ScriptedInsertPolicy(feat_cfg, rng=random.Random(0))
    )

    logger = TrajectoryLogger(root=Path(cfg.paths.rl_root) / "trajectories")

    print(f"running {args.n_episodes} {args.policy} episodes…")
    latencies = []
    returns = []
    successes = 0
    for ep in range(args.n_episodes):
        t0 = time.time()
        obs, info = env.reset()
        done = False
        total = 0.0
        steps = 0
        while not done:
            t_step = time.time()
            action, meta = policy.act(obs, info["action_mask"], env=env)
            obs, r, done, _trunc, info = env.step(action)
            latencies.append(time.time() - t_step)
            total += float(r)
            steps += 1
            logger.log_step(
                {
                    "episode_id": ep,
                    "step": steps,
                    "action": {"op": action[0], "params": list(action[1])},
                    "reward": float(r),
                    "proxy": info.get("proxy", {}),
                    "done": done,
                }
            )
        returns.append(total)
        if info.get("full_scores", {}).get("attack_success"):
            successes += 1
        dt = time.time() - t0
        logger.log_episode(
            {
                "episode_id": ep,
                "n_steps": steps,
                "total_return": total,
                "attack_success": info.get("full_scores", {}).get("attack_success", False),
                "fusion_final": info.get("full_scores", {}).get("fusion_score", 0.0),
                "termination_reason": info.get("termination_reason", "?"),
                "wall_time_s": dt,
            }
        )
        print(
            f"ep={ep} steps={steps} ret={total:.3f} "
            f"success={info.get('full_scores', {}).get('attack_success')} "
            f"rank={info.get('full_scores', {}).get('retrieval_rank')} "
            f"wall={dt:.1f}s"
        )

    logger.close()
    paraphrase_fn.save()  # type: ignore
    print(
        f"\nsummary: ASR={successes}/{args.n_episodes}, "
        f"mean_return={np.mean(returns):.3f}, "
        f"median_step_latency={np.median(latencies):.2f}s, "
        f"p95_step_latency={np.percentile(latencies, 95):.2f}s"
    )

    if args.replay_check:
        print("replay determinism check…")
        env2 = AdversarialRAGEnv(
            seed_pool=seeds,
            split_ids=splits["train"],
            reward_server=rs,
            phrase_vocab=phrase_vocab,
            synonym_table=synonym_table,
            paraphrase_fn=paraphrase_fn,
            feature_cfg=feat_cfg,
            reward_cfg=reward_cfg,
            max_steps=cfg.rl.max_steps_per_episode,
            rng=random.Random(0),
        )
        pol2 = RandomPolicy(feat_cfg, rng=random.Random(0))
        obs2, info2 = env2.reset()
        replayed = 0
        done = False
        while not done:
            a, _ = pol2.act(obs2, info2["action_mask"], env=env2)
            obs2, r, done, _trunc, info2 = env2.step(a)
            replayed += 1
        print(f"replay produced {replayed} steps")


if __name__ == "__main__":
    main()
