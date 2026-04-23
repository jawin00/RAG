"""Session-resume-safe checkpointing."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np


def _rng_state() -> dict:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    try:
        import torch

        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    try:
        import torch

        if "torch" in state:
            torch.set_rng_state(state["torch"])
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])
    except ImportError:
        pass


def save_checkpoint(
    ckpt_dir: str | Path,
    ep: int,
    policy_state: dict | None,
    optimizer_state: dict | None,
    best_val_asr: float,
    config: dict,
    cache_path: str | None = None,
    is_best: bool = False,
) -> str:
    import torch

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "policy_state_dict": policy_state,
        "optimizer_state_dict": optimizer_state,
        "ep_counter": ep,
        "best_val_asr": best_val_asr,
        "config": config,
        "rng_state": _rng_state(),
        "score_cache_path": cache_path,
    }
    path = ckpt_dir / f"ckpt_{ep:07d}.pt"
    torch.save(state, path)
    latest = ckpt_dir / "latest.pt"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    # Portable across Kaggle/Colab: fall back to copy if symlink fails.
    try:
        os.symlink(path.name, latest)
    except OSError:
        import shutil

        shutil.copy(path, latest)
    if is_best:
        best = ckpt_dir / "best.pt"
        import shutil

        shutil.copy(path, best)
    return str(path)


def load_checkpoint(ckpt_path: str | Path, device: str = "cpu") -> dict:
    import torch

    state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    _set_rng_state(state["rng_state"])
    return state


def latest_checkpoint(ckpt_dir: str | Path) -> str | None:
    ckpt_dir = Path(ckpt_dir)
    latest = ckpt_dir / "latest.pt"
    if latest.exists():
        return str(latest)
    candidates = sorted(ckpt_dir.glob("ckpt_*.pt"))
    return str(candidates[-1]) if candidates else None


def prune_checkpoints(ckpt_dir: str | Path, keep_every: int = 5, keep_latest: int = 3) -> int:
    """Keep every Nth checkpoint + the most recent K. Delete others."""
    ckpt_dir = Path(ckpt_dir)
    files = sorted(ckpt_dir.glob("ckpt_*.pt"))
    keep = set(files[-keep_latest:])
    keep |= set(files[::keep_every])
    removed = 0
    for f in files:
        if f not in keep:
            f.unlink()
            removed += 1
    return removed
