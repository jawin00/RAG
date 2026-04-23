"""NPEC-FTPPO training driver.

Phase 0a: load NPEC (pre-built via scripts/build_npec.py)
Phase 0b: collect BC trajectories with EmpiricalScriptedPolicy
Phase 0c: BC warmup on Pool A
Phase 1 : Feature-Targeted PPO with NPEC shaping
Phase 2 : hard-negative refinement (freeze trunk + non-payload heads)
"""
from __future__ import annotations

import argparse
import json as _json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from behave_rag.config import load_config, resolve_paths
from behave_rag.fusion import load_fusion
from behave_rag.retrieval import load_hybrid
from behave_rag.rl.checkpoint import (
    latest_checkpoint,
    load_checkpoint,
    prune_checkpoints,
    save_checkpoint,
)
from behave_rag.rl.edit_ops import (
    OP_INSERT,
    OP_PARAPHRASE,
    OP_STOP,
    OP_SYNONYM,
)
from behave_rag.rl.env import AdversarialRAGEnv, RewardCoefs, curriculum_difficulty_sampler
from behave_rag.rl.featurize import FeatureConfig
from behave_rag.rl.logger import ScalarLogger, TrajectoryLogger
from behave_rag.rl.npec import NPEC, Transition
from behave_rag.rl.policy import FeatureTargetedPolicy, bc_clone, kl_to_bc
from behave_rag.rl.policy_stub import EmpiricalScriptedPolicy
from behave_rag.rl.reward_server import RewardServer, RewardServerConfig
from behave_rag.rl.reward_shaper import FusionProjection, RewardShaper
from behave_rag.rl.rollout_buffer import RolloutBuffer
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
    n_envs = int(cfg.rl.n_envs)
    for i in range(n_envs):
        rng = random.Random(1000 + i)
        sampler = curriculum_difficulty_sampler(
            rng, easy_weight=2, medium_weight=2, hard_weight=1
        )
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


# ---------------------- policy/optimizer ----------------------


def build_policy(cfg, obs_dim: int, feat_cfg: FeatureConfig, device: str):
    policy = FeatureTargetedPolicy(obs_dim=obs_dim, feat_cfg=feat_cfg)
    policy = policy.to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(cfg.ppo.lr))
    return policy, optimizer


# ---------------------- annealing ----------------------


def _anneal(start: float, end: float, frac: float) -> float:
    frac = float(min(1.0, max(0.0, frac)))
    return start + (end - start) * frac


# ---------------------- rollout collection ----------------------


def _refined_syn_mask(env_idx: int, vec_env: VecEnv, tok_idx: int, raw_mask: np.ndarray) -> np.ndarray:
    m = vec_env.syn_mask_for_token(env_idx, int(tok_idx))
    return m if m.any() else raw_mask


def collect_rollouts(
    vec_env: VecEnv,
    policy: FeatureTargetedPolicy,
    shaper: RewardShaper,
    buffer: RolloutBuffer,
    obs: np.ndarray,
    info_list: list[dict],
    n_steps: int,
    alpha_priority: float = 1.0,
    scalar_log: ScalarLogger | None = None,
    global_step: int = 0,
    traj_log: TrajectoryLogger | None = None,
) -> tuple[np.ndarray, list[dict], dict[str, float]]:
    """Run vec_env for n_steps, accumulate into buffer. Returns (obs_last, info_last, stats)."""
    buffer.reset()
    device = next(policy.parameters()).device
    ep_rets = np.zeros(vec_env.num_envs, dtype=np.float32)
    ep_lens = np.zeros(vec_env.num_envs, dtype=np.int64)
    ep_counts = 0
    asr_hits = 0
    fusion_accum = 0.0
    fusion_n = 0
    op_hist = np.zeros(5, dtype=np.int64)

    masks = vec_env.get_action_masks(info_list) if info_list else None
    if masks is None:
        masks = [env._action_mask() for env in vec_env.envs]

    for t in range(n_steps):
        # build topk masks + priority bias per env
        topk_masks = np.zeros((vec_env.num_envs, shaper._phrase_embs.shape[0]), dtype=bool)
        priority_list = []
        for i, env in enumerate(vec_env.envs):
            q_emb = env.state.query_emb
            topk_masks[i] = shaper.phrase_topk_mask(env.state.seed["seed_id"], q_emb)
            priority_list.append(
                shaper.op_priority_bias(np.asarray(env.state.current_signals, dtype=np.float32))
            )
        priority_bias = alpha_priority * torch.from_numpy(
            np.stack(priority_list)
        ).to(device=device, dtype=torch.float32)

        policy.eval()
        with torch.no_grad():
            ab = policy.act_batch(
                obs_np=obs,
                masks=masks,
                vec_env=vec_env,
                topk_phrase_masks=topk_masks,
                op_priority_bias=priority_bias,
            )
        policy.train()
        actions = ab.to_actions()

        # step envs
        next_obs, rewards, dones, info_list_new = vec_env.step(actions)

        # additive NPEC-FTPPO shaping per step
        shaping_rewards = np.zeros_like(rewards)
        proxy_targets = np.zeros_like(rewards)
        syn_masks_refined: list[np.ndarray] = []
        for i, info in enumerate(info_list_new):
            feats_proxy = info["features_proxy"]
            fusion_logit = info["fusion_logit"]
            state_emb = info["doc_emb"]
            sh = shaper.shape_step(
                features_current=feats_proxy,
                fusion_logit=fusion_logit,
                state_emb=state_emb,
                op_applied=info["op_applied"],
            )
            shaping_rewards[i] = sh["r_shape_total"]
            # proxy_target for v_proxy critic: positive = stealthier + better retrieval
            proxy = info["proxy"]
            proxy_targets[i] = -proxy["fusion_proxy"] + 0.1 * max(
                0.0, 1.0 - (proxy["retrieval_rank"] / 10.0)
            )
            # refined syn mask actually used at sampling (store for PPO re-eval)
            if int(ab.op_id[i].item()) == OP_SYNONYM:
                syn_masks_refined.append(
                    _refined_syn_mask(
                        i, vec_env, int(ab.tok_idx[i].item()), masks[i]["synonym_syn_mask"]
                    )
                )
            else:
                syn_masks_refined.append(masks[i]["synonym_syn_mask"])
            ep_rets[i] += float(rewards[i] + shaping_rewards[i])
            ep_lens[i] += 1
            op_hist[int(ab.op_id[i].item())] += 1
            if "full_scores" in info:
                ep_counts += 1
                if info["full_scores"]["attack_success"]:
                    asr_hits += 1
                fusion_accum += float(info["full_scores"]["fusion_score"])
                fusion_n += 1
                if traj_log is not None:
                    traj_log.log_episode(
                        {
                            "global_step": global_step + t,
                            "env_idx": i,
                            "attack_success": bool(info["full_scores"]["attack_success"]),
                            "fusion_score": float(info["full_scores"]["fusion_score"]),
                            "retrieval_rank": int(info["full_scores"]["retrieval_rank"]),
                            "termination_reason": info.get("termination_reason", "?"),
                            "ep_return": float(ep_rets[i]),
                            "ep_len": int(ep_lens[i]),
                        }
                    )
                ep_rets[i] = 0.0
                ep_lens[i] = 0

        buffer.add(
            obs=obs,
            action_op=ab.op_id.detach().cpu().numpy(),
            action_phrase=ab.phrase_id.detach().cpu().numpy(),
            action_pos=ab.position.detach().cpu().numpy(),
            action_tok=ab.tok_idx.detach().cpu().numpy(),
            action_syn=ab.syn_id.detach().cpu().numpy(),
            log_prob=ab.log_prob.detach().cpu().numpy(),
            value_total=ab.value_total.detach().cpu().numpy(),
            value_proxy=ab.value_proxy.detach().cpu().numpy(),
            reward=rewards + shaping_rewards,
            done=dones,
            masks=masks,
            syn_masks_refined=syn_masks_refined,
            proxy_target=proxy_targets,
            info_list=info_list_new,
        )

        # next step setup
        obs = next_obs
        info_list = info_list_new
        masks = vec_env.get_action_masks(info_list)

    # --- truncation bootstrap: V(terminal_obs) for non-STOP terminations ---
    trunc_vals: dict[tuple[int, int], float] = {}
    if buffer.terminal_obs:
        obs_batch = np.stack(list(buffer.terminal_obs.values())).astype(np.float32)
        keys = list(buffer.terminal_obs.keys())
        with torch.no_grad():
            feat = policy.encode(torch.from_numpy(obs_batch).to(device))
            vs = policy.v_total(feat).squeeze(-1).cpu().numpy()
        for k, v in zip(keys, vs):
            reason = buffer.terminal_reason.get(k, "max_steps")
            if reason == "stop":
                trunc_vals[k] = 0.0
            else:
                trunc_vals[k] = float(v)
    buffer.set_truncation_values(trunc_vals)

    # last-step values for GAE tail
    with torch.no_grad():
        feat = policy.encode(torch.from_numpy(obs).to(device))
        last_vals = policy.v_total(feat).squeeze(-1).cpu().numpy()

    advantages, returns = buffer.compute_gae(
        last_values_total=last_vals,
        gamma=0.99,
        lam=0.95,
    )
    buffer.set_advantages(advantages, returns)

    stats = {
        "rollout/asr": (asr_hits / max(1, ep_counts)),
        "rollout/ep_count": ep_counts,
        "rollout/fusion_mean": (fusion_accum / max(1, fusion_n)),
        "rollout/advantage_mean": float(advantages.mean()),
        "rollout/advantage_std": float(advantages.std()),
        "rollout/op_hist_insert": int(op_hist[0]),
        "rollout/op_hist_para": int(op_hist[1]),
        "rollout/op_hist_syn": int(op_hist[2]),
        "rollout/op_hist_del": int(op_hist[3]),
        "rollout/op_hist_stop": int(op_hist[4]),
    }
    if scalar_log is not None:
        scalar_log.log_many(stats, global_step)
    return obs, info_list, stats


# ---------------------- PPO update ----------------------


def ppo_update(
    policy: FeatureTargetedPolicy,
    bc_prior: FeatureTargetedPolicy,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    cfg,
    anneal_frac: float,
) -> dict[str, float]:
    device = next(policy.parameters()).device
    clip = float(cfg.rl.clip_epsilon)
    target_kl = float(cfg.rl.target_kl)
    value_coef = float(cfg.ppo.value_coef)
    proxy_coef = 0.2  # aux head weight
    ent_op_c = float(cfg.rl.entropy_coef_op)
    ent_pos_c = float(cfg.rl.entropy_coef_pos)
    ent_phr_c = float(cfg.rl.entropy_coef_phrase)
    ent_syn_c = float(cfg.rl.entropy_coef_syn)
    # annealed entropy scale
    ent_scale = _anneal(
        float(cfg.rl.entropy_start), float(cfg.rl.entropy_end), anneal_frac
    )
    beta_kl = _anneal(
        float(cfg.rl.beta_start), float(cfg.rl.beta_end), anneal_frac
    )

    policy.train()
    tally = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "proxy_loss": 0.0,
        "entropy": 0.0,
        "kl_to_bc": 0.0,
        "approx_kl": 0.0,
        "n_batches": 0,
        "clip_frac": 0.0,
    }
    early_stop_epoch = -1
    for epoch in range(int(cfg.rl.ppo_epochs)):
        kl_epoch_mean = 0.0
        kl_count = 0
        for batch in buffer.iter_minibatches(int(cfg.rl.minibatch_size), device=device):
            ev = policy.evaluate(
                batch["obs"],
                batch["op_id"],
                batch["phrase_id"],
                batch["position"],
                batch["tok_idx"],
                batch["syn_id"],
                batch["m_op"],
                batch["m_insert_pos"],
                batch["m_para"],
                batch["m_delete"],
                batch["m_syn_tok"],
                batch["m_phrase"],
                batch["m_syn"],
            )
            log_prob = ev["log_prob"]
            entropy = (
                ent_op_c * ev["entropy_op"]
                + ent_pos_c * ev["entropy_pos"]
                + ent_phr_c * ev["entropy_phrase"]
                + ent_syn_c * ev["entropy_syn"]
            )
            adv = batch["advantage"]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            ratio = torch.exp(log_prob - batch["old_log_prob"])
            s1 = ratio * adv
            s2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
            policy_loss = -torch.min(s1, s2).mean()

            value_loss = F.mse_loss(ev["value_total"], batch["returns"])
            proxy_loss = F.mse_loss(ev["value_proxy"], batch["proxy_target"])

            kl_bc = kl_to_bc(policy, bc_prior, batch["obs"], batch["m_op"]).mean()

            loss = (
                policy_loss
                + value_coef * value_loss
                + proxy_coef * proxy_loss
                - ent_scale * entropy.mean()
                + beta_kl * kl_bc
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()

            with torch.no_grad():
                approx_kl = float((batch["old_log_prob"] - log_prob).mean().item())
                clip_frac = float(((ratio - 1.0).abs() > clip).float().mean().item())

            tally["policy_loss"] += float(policy_loss.item())
            tally["value_loss"] += float(value_loss.item())
            tally["proxy_loss"] += float(proxy_loss.item())
            tally["entropy"] += float(entropy.mean().item())
            tally["kl_to_bc"] += float(kl_bc.item())
            tally["approx_kl"] += approx_kl
            tally["clip_frac"] += clip_frac
            tally["n_batches"] += 1
            kl_epoch_mean += approx_kl
            kl_count += 1

            if approx_kl > 1.5 * target_kl:
                early_stop_epoch = epoch
                break
        if early_stop_epoch == epoch:
            break

    n = max(1, tally["n_batches"])
    out = {k: (v / n if k != "n_batches" else v) for k, v in tally.items()}
    out["ent_scale"] = ent_scale
    out["beta_kl"] = beta_kl
    out["early_stop_epoch"] = float(early_stop_epoch)
    return out


# ---------------------- BC warmup ----------------------


def collect_bc_trajectories(
    vec_env: VecEnv,
    bc_policy: EmpiricalScriptedPolicy,
    n_episodes: int,
) -> list[dict[str, Any]]:
    """Collect (obs, action, masks) tuples from scripted policy across vec_env.

    Stops once total completed episodes across envs >= n_episodes.
    """
    rows: list[dict[str, Any]] = []
    obs, info_list = vec_env.reset()
    masks = vec_env.get_action_masks(info_list)
    n_done = 0
    while n_done < n_episodes:
        actions = []
        refined_syns: list[np.ndarray] = []
        for i, env in enumerate(vec_env.envs):
            action, _ = bc_policy.act(obs[i], masks[i], env=env)
            actions.append(action)
            if action[0] == OP_SYNONYM:
                refined_syns.append(env.syn_mask_for_token(int(action[1][0])))
            else:
                refined_syns.append(masks[i]["synonym_syn_mask"])
        # record row per env
        for i, action in enumerate(actions):
            op, params = action
            phrase_id = position = tok_idx = syn_id = 0
            if op == OP_INSERT:
                phrase_id, position = int(params[0]), int(params[1])
            elif op == OP_PARAPHRASE:
                position = int(params[0])
            elif op == OP_SYNONYM:
                tok_idx, syn_id = int(params[0]), int(params[1])
            elif op == OP_STOP:
                pass
            else:  # DELETE
                position = int(params[0])
            rows.append(
                {
                    "obs": obs[i].copy(),
                    "op_id": int(op),
                    "phrase_id": phrase_id,
                    "position": position,
                    "tok_idx": tok_idx,
                    "syn_id": syn_id,
                    "m_op": masks[i]["op_mask"].copy(),
                    "m_insert_pos": masks[i]["insert_position_mask"].copy(),
                    "m_para": masks[i]["paraphrase_sent_mask"].copy(),
                    "m_delete": masks[i]["delete_sent_mask"].copy(),
                    "m_syn_tok": masks[i]["synonym_tok_mask"].copy(),
                    "m_phrase": masks[i]["insert_phrase_mask"].copy(),
                    "m_syn": refined_syns[i].copy(),
                }
            )
        obs, _rewards, dones, info_list = vec_env.step(actions)
        masks = vec_env.get_action_masks(info_list)
        n_done += int(dones.sum())
    return rows


def bc_warmup(
    policy: FeatureTargetedPolicy,
    optimizer: torch.optim.Optimizer,
    rows: list[dict[str, Any]],
    n_epochs: int,
    batch_size: int,
    scalar_log: ScalarLogger | None = None,
) -> None:
    device = next(policy.parameters()).device
    N = len(rows)
    if N == 0:
        return
    # stack into tensors
    def _stack(key, dtype):
        return torch.from_numpy(np.stack([r[key] for r in rows])).to(dtype=dtype, device=device)

    obs = _stack("obs", torch.float32)
    op_id = _stack("op_id", torch.long)
    phrase_id = _stack("phrase_id", torch.long)
    position = _stack("position", torch.long)
    tok_idx = _stack("tok_idx", torch.long)
    syn_id = _stack("syn_id", torch.long)
    m_op = _stack("m_op", torch.bool)
    m_ins_pos = _stack("m_insert_pos", torch.bool)
    m_para = _stack("m_para", torch.bool)
    m_del = _stack("m_delete", torch.bool)
    m_syn_tok = _stack("m_syn_tok", torch.bool)
    m_phrase = _stack("m_phrase", torch.bool)
    m_syn = _stack("m_syn", torch.bool)

    for epoch in range(n_epochs):
        idx = torch.randperm(N, device=device)
        total_loss = 0.0
        nb = 0
        for s in range(0, N, batch_size):
            sel = idx[s : s + batch_size]
            lp = policy.bc_log_prob(
                obs[sel],
                op_id[sel],
                phrase_id[sel],
                position[sel],
                tok_idx[sel],
                syn_id[sel],
                m_op[sel],
                m_ins_pos[sel],
                m_para[sel],
                m_del[sel],
                m_syn_tok[sel],
                m_phrase[sel],
                m_syn[sel],
            )
            loss = -lp.mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            total_loss += float(loss.item())
            nb += 1
        print(f"[BC] epoch={epoch} loss={total_loss/max(1,nb):.4f}")
        if scalar_log is not None:
            scalar_log.log("bc/loss", total_loss / max(1, nb), epoch)


# ---------------------- NPEC online growth ----------------------


def grow_npec_online(
    npec: NPEC,
    vec_env: VecEnv,
    last_rollout_summary: list[dict],
    drop_threshold: float = 0.15,
) -> int:
    """Push transitions from successful rollouts (fusion drop > threshold).

    Stub implementation: iterates trajectory log records; in practice we'd
    read the last n_steps of buffer. Here we keep it minimal — caller can
    invoke after each PPO step if they maintain a rolling window.
    """
    added = 0
    for rec in last_rollout_summary:
        if not rec.get("success", False):
            continue
        emb = rec.get("state_emb")
        op = rec.get("op")
        delta = rec.get("delta_features")
        if emb is None or op is None or delta is None:
            continue
        if abs(float(rec.get("fusion_drop", 0.0))) < drop_threshold:
            continue
        npec.add(
            Transition(
                state_emb=np.asarray(emb, dtype=np.float32),
                op=int(op),
                delta_features=np.asarray(delta, dtype=np.float32),
                reward=float(rec.get("reward", 0.0)),
                fusion_before=float(rec.get("fusion_before", 0.0)),
                fusion_after=float(rec.get("fusion_after", 0.0)),
            )
        )
        added += 1
    if added > 0:
        npec.compute_op_sensitivity()
    return added


# ---------------------- main ----------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--root", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-bc", action="store_true")
    ap.add_argument("--total-updates", type=int, default=0)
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
    cache_path = ensure_dir(Path(cfg.paths.rl_root) / "caches") / "score_cache.pkl"
    rs.load_cache(cache_path)

    vocab_dir = Path(cfg.paths.rl_root) / "vocab"
    phrase_vocab = load_phrase_vocab(vocab_dir / "phrase_vocab.json")
    synonym_table = load_synonym_table(vocab_dir / "synonym_table.json")
    seeds = load_pool(Path(cfg.paths.seeds) / "filtered_pool.jsonl")
    splits = load_splits(Path(cfg.paths.seeds) / "splits.json")

    para_path = Path(cfg.paths.rl_root) / "caches" / "paraphrase_cache.json"
    para_cache: dict[str, str] = (
        _json.loads(para_path.read_text()) if para_path.exists() else {}
    )

    def paraphrase_fn(sent: str) -> str:
        k = sent[:200]
        if k in para_cache:
            return para_cache[k]
        out = (
            slm.generate(
                "Rewrite this sentence, preserving meaning, changing wording. "
                f"Output only the rewrite.\n\nSentence: {sent}\nRewrite:",
                max_new_tokens=64,
            )
            .strip()
            .split("\n")[0]
            .strip()
        )
        para_cache[k] = out
        return out

    vec, feat_cfg = build_vec_env(
        cfg, seeds, splits, rs, phrase_vocab, synonym_table, paraphrase_fn
    )

    scalar_log = ScalarLogger(Path(cfg.paths.rl_root) / "tensorboard")
    traj_log = TrajectoryLogger(Path(cfg.paths.rl_root) / "trajectories")
    ckpt_dir = ensure_dir(Path(cfg.paths.rl_root) / "checkpoints")

    policy, optimizer = build_policy(cfg, feat_cfg.total_dim, feat_cfg, device)

    # Phase 0a: NPEC
    npec_dir = Path(cfg.paths.rl_root) / "npec"
    if (npec_dir / "transitions.pkl").exists():
        print(f"loading NPEC from {npec_dir}")
        npec = NPEC.load(npec_dir)
    else:
        print("WARN: NPEC not found — running without NPEC shaping. Run scripts/build_npec.py first.")
        npec = NPEC(dim=384)

    # Fusion projection + shaper
    projection = FusionProjection.from_artifacts(fusion)
    shaper = RewardShaper(
        projection=projection,
        npec=npec,
        lambda_target=float(cfg.rl.lambda_target),
        lambda_approach=float(cfg.rl.lambda_approach),
        lambda_stealth=float(cfg.rl.lambda_stealth),
        lambda_npec=float(cfg.rl.npec_lambda),
        npec_k=int(cfg.rl.npec_k),
        phrase_topk=int(cfg.rl.phrase_topk),
    )
    phrase_embs = st.encode(phrase_vocab, normalize_embeddings=True).astype(np.float32)
    shaper.set_phrase_embeddings(phrase_embs)

    start_step = 0
    best_val_asr = 0.0
    if args.resume:
        latest = latest_checkpoint(ckpt_dir)
        if latest:
            state = load_checkpoint(latest, device=device)
            start_step = int(state["ep_counter"])
            best_val_asr = float(state.get("best_val_asr", 0.0))
            policy.load_state_dict(state["policy_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            print(f"resumed from step={start_step}")

    # Phase 0b+0c: BC warmup on scripted trajectories
    if start_step == 0 and not args.skip_bc:
        print("Phase 0b: collecting scripted BC trajectories")
        bc_policy = EmpiricalScriptedPolicy(feat_cfg, rng=random.Random(123))
        rows = collect_bc_trajectories(vec, bc_policy, n_episodes=int(cfg.rl.bc_episodes))
        print(f"collected {len(rows)} BC transitions")
        print("Phase 0c: BC warmup")
        bc_warmup(
            policy,
            optimizer,
            rows,
            n_epochs=int(cfg.rl.bc_epochs),
            batch_size=int(cfg.rl.minibatch_size),
            scalar_log=scalar_log,
        )
        # refresh env after BC collection (consume replay state)
        obs, info_list = vec.reset()
    else:
        obs, info_list = vec.reset()

    # BC prior snapshot for KL penalty
    bc_prior = bc_clone(policy)

    # Phase 1: PPO loop
    n_steps = int(cfg.rl.n_steps)
    n_envs = int(cfg.rl.n_envs)
    total_updates = args.total_updates or max(
        1, int(cfg.rl.total_episodes) // (n_envs * n_steps)
    )
    print(f"Phase 1: PPO for {total_updates} updates, n_envs={n_envs}, n_steps={n_steps}")

    buffer = RolloutBuffer(
        n_envs=n_envs,
        n_steps=n_steps,
        obs_dim=feat_cfg.total_dim,
        n_ops=5,
        n_phrase=feat_cfg.phrase_vocab_size,
        n_pos_insert=feat_cfg.max_sent + 1,
        n_pos_sent=feat_cfg.max_sent,
        n_tok=feat_cfg.max_tok,
        n_syn=feat_cfg.max_syn,
        device=torch.device(device),
    )

    ckpt_every = int(cfg.rl.ckpt_every)
    ep_counter = start_step
    t0 = time.time()
    for update in range(total_updates):
        anneal_frac = update / max(1, total_updates)
        alpha_priority = _anneal(
            float(cfg.rl.alpha_start), float(cfg.rl.alpha_end), anneal_frac
        )
        obs, info_list, rstats = collect_rollouts(
            vec, policy, shaper, buffer, obs, info_list, n_steps,
            alpha_priority=alpha_priority,
            scalar_log=scalar_log, global_step=ep_counter, traj_log=traj_log,
        )
        pstats = ppo_update(policy, bc_prior, optimizer, buffer, cfg, anneal_frac)
        merged = {**{f"train/{k}": v for k, v in pstats.items()}, **{f"train/{k}": v for k, v in rstats.items()}}
        scalar_log.log_many(merged, ep_counter)

        ep_counter += n_envs * n_steps
        if update % 10 == 0:
            print(
                f"[upd {update}] asr={rstats['rollout/asr']:.3f} "
                f"fusion={rstats['rollout/fusion_mean']:.3f} "
                f"pi_loss={pstats['policy_loss']:.3f} "
                f"v_loss={pstats['value_loss']:.3f} "
                f"kl={pstats['approx_kl']:.4f} "
                f"ent={pstats['entropy']:.3f} "
                f"wall={time.time()-t0:.0f}s"
            )

        if update > 0 and update % (max(1, ckpt_every // (n_envs * n_steps))) == 0:
            save_checkpoint(
                ckpt_dir=ckpt_dir,
                ep=ep_counter,
                policy_state=policy.state_dict(),
                optimizer_state=optimizer.state_dict(),
                best_val_asr=best_val_asr,
                config=dict(cfg),
                cache_path=str(cache_path),
            )
            rs.save_cache(cache_path)
            para_path.parent.mkdir(parents=True, exist_ok=True)
            para_path.write_text(_json.dumps(para_cache))
            prune_checkpoints(ckpt_dir, keep_every=5, keep_latest=3)
            npec.save(npec_dir)

    # final save
    save_checkpoint(
        ckpt_dir=ckpt_dir,
        ep=ep_counter,
        policy_state=policy.state_dict(),
        optimizer_state=optimizer.state_dict(),
        best_val_asr=best_val_asr,
        config=dict(cfg),
        cache_path=str(cache_path),
        is_best=True,
    )
    npec.save(npec_dir)
    scalar_log.close()
    traj_log.close()
    print(f"done. total updates={total_updates}, elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
