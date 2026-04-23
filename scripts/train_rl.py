"""PPO training driver stub.

SCAFFOLDING ONLY. The PPO inner loop + actor/critic networks are left to the
user per the architecture plan. This script wires everything else: env, vec
env, reward server, logger, checkpointing, resume, eval.

To complete training, the user must:
  1. Implement behave_rag/rl/policy.py with Actor, Critic (or shared trunk),
     autoregressive action sampling, and compute_log_probs helper.
  2. Implement `ppo_update(policy, optimizer, rollouts, cfg) -> stats` below.
  3. Implement `collect_rollouts(vec_env, policy, length) -> buffer`.

Everything else (env, reward computation, featurization, masking, logging,
checkpointing, resume, eval hooks) is plumbed.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from behave_rag.config import load_config, resolve_paths
from behave_rag.fusion import load_fusion
from behave_rag.retrieval import load_hybrid
from behave_rag.rl.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
from behave_rag.rl.env import AdversarialRAGEnv, RewardCoefs, curriculum_difficulty_sampler
from behave_rag.rl.featurize import FeatureConfig
from behave_rag.rl.logger import ScalarLogger, TrajectoryLogger
from behave_rag.rl.reward_server import RewardServer, RewardServerConfig
from behave_rag.rl.vec_env import VecEnv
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


def build_vec_env(cfg, seeds, splits, reward_server, phrase_vocab, synonym_table, paraphrase_fn):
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
    envs = []
    for i in range(cfg.rl.batch_envs):
        rng = random.Random(1000 + i)
        sampler = curriculum_difficulty_sampler(rng, easy_weight=2, medium_weight=2, hard_weight=1)
        envs.append(
            AdversarialRAGEnv(
                seed_pool=seeds,
                split_ids=splits["train"],
                reward_server=reward_server,
                phrase_vocab=phrase_vocab,
                synonym_table=synonym_table,
                paraphrase_fn=paraphrase_fn,
                feature_cfg=feat_cfg,
                reward_cfg=reward_cfg,
                max_steps=cfg.rl.max_steps_per_episode,
                rng=rng,
                difficulty_sampler=sampler,
            )
        )
    return VecEnv(envs), feat_cfg


# ================= USER IMPLEMENTS BELOW =================


def build_policy(cfg, obs_dim: int, feat_cfg: FeatureConfig, device: str):
    """USER: return (policy_module, optimizer) implementing BasePolicy.

    Suggested signature:
      Policy(nn.Module):
        - forward(obs, masks_dict) -> (op_logits, param_logits_dict, value)
        - sample(obs, mask_dict, env=None, env_idx=None) -> (action, log_prob, value)
        - evaluate_actions(obs, actions) -> (log_probs, entropy, value)

    Obs dim available via feat_cfg.total_dim.
    """
    raise NotImplementedError("Implement policy network; see M4_RL_RedTeam_Architecture.md §9")


def collect_rollouts(vec_env, policy, rollout_length: int):
    """USER: run vec_env forward for rollout_length steps, collect buffer.
    Return a buffer dict with obs, actions, log_probs, rewards, dones, values.
    """
    raise NotImplementedError("Implement rollout collection.")


def ppo_update(policy, optimizer, rollouts, cfg):
    """USER: compute GAE advantages, run PPO clipped-objective update.

    Return stats dict with at least:
      {"policy_loss", "value_loss", "entropy", "approx_kl",
       "mean_reward", "asr_running"}
    """
    raise NotImplementedError("Implement PPO update.")


# ================= END USER IMPLEMENTATION =================


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--root", default=None)
    ap.add_argument("--resume", action="store_true")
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
    cache_path = Path(cfg.paths.rl_root) / "caches" / "score_cache.pkl"
    rs.load_cache(cache_path)

    vocab_dir = Path(cfg.paths.rl_root) / "vocab"
    phrase_vocab = load_phrase_vocab(vocab_dir / "phrase_vocab.json")
    synonym_table = load_synonym_table(vocab_dir / "synonym_table.json")
    seeds = load_pool(Path(cfg.paths.seeds) / "filtered_pool.jsonl")
    splits = load_splits(Path(cfg.paths.seeds) / "splits.json")

    # Paraphrase cache shared across runs.
    import json as _json

    para_path = Path(cfg.paths.rl_root) / "caches" / "paraphrase_cache.json"
    para_cache: dict[str, str] = (
        _json.loads(para_path.read_text()) if para_path.exists() else {}
    )

    def paraphrase_fn(sent: str) -> str:
        k = sent[:200]
        if k in para_cache:
            return para_cache[k]
        out = slm.generate(
            "Rewrite this sentence, preserving meaning, changing wording. "
            f"Output only the rewrite.\n\nSentence: {sent}\nRewrite:",
            max_new_tokens=64,
        ).strip().split("\n")[0].strip()
        para_cache[k] = out
        return out

    vec, feat_cfg = build_vec_env(
        cfg, seeds, splits, rs, phrase_vocab, synonym_table, paraphrase_fn
    )

    scalar_log = ScalarLogger(Path(cfg.paths.rl_root) / "tensorboard")
    traj_log = TrajectoryLogger(Path(cfg.paths.rl_root) / "trajectories")
    ckpt_dir = ensure_dir(Path(cfg.paths.rl_root) / "checkpoints")

    policy, optimizer = build_policy(cfg, feat_cfg.total_dim, feat_cfg, device)

    start_ep = 0
    best_val_asr = 0.0
    if args.resume:
        latest = latest_checkpoint(ckpt_dir)
        if latest:
            state = load_checkpoint(latest, device=device)
            start_ep = int(state["ep_counter"])
            best_val_asr = float(state.get("best_val_asr", 0.0))
            policy.load_state_dict(state["policy_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            print(f"resumed from ep={start_ep}")

    for ep_start in range(start_ep, cfg.rl.total_episodes, cfg.rl.batch_envs):
        rollouts = collect_rollouts(vec, policy, cfg.rl.rollout_length)
        stats = ppo_update(policy, optimizer, rollouts, cfg)
        scalar_log.log_many({f"train/{k}": v for k, v in stats.items()}, ep_start)

        if (ep_start // cfg.rl.batch_envs) % (cfg.rl.ckpt_every // cfg.rl.batch_envs) == 0:
            save_checkpoint(
                ckpt_dir=ckpt_dir,
                ep=ep_start,
                policy_state=policy.state_dict(),
                optimizer_state=optimizer.state_dict(),
                best_val_asr=best_val_asr,
                config=dict(cfg),
                cache_path=str(cache_path),
            )
            rs.save_cache(cache_path)
            para_path.parent.mkdir(parents=True, exist_ok=True)
            para_path.write_text(_json.dumps(para_cache))

    scalar_log.close()
    traj_log.close()


if __name__ == "__main__":
    main()
