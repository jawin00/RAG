"""Trajectory logger + TensorBoard scalar sink."""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


class TrajectoryLogger:
    """Appends JSONL records; rotates files every N episodes."""

    def __init__(self, root: str | Path, rotate_every: int = 1000):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.rotate_every = rotate_every
        self._fh = None
        self._current_window = -1

    def _open_for(self, episode_id: int):
        window = episode_id // self.rotate_every
        if window != self._current_window:
            self.close()
            start = window * self.rotate_every
            end = start + self.rotate_every - 1
            path = self.root / f"ep_{start:07d}-{end:07d}.jsonl.gz"
            self._fh = gzip.open(path, "at")
            self._current_window = window
        return self._fh

    def log_step(self, record: dict) -> None:
        fh = self._open_for(record.get("episode_id", 0))
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_episode(self, summary: dict) -> None:
        path = self.root / "episode_summaries.jsonl"
        with open(path, "a") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class ScalarLogger:
    """TensorBoard-backed scalar logger. Degrades gracefully if TB missing."""

    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(self.log_dir))
        except ImportError:
            self.writer = None
        self._running: dict[str, list[float]] = defaultdict(list)

    def log(self, key: str, value: float, step: int) -> None:
        if self.writer is not None:
            self.writer.add_scalar(key, value, step)
        self._running[key].append(float(value))

    def log_many(self, records: dict[str, float], step: int) -> None:
        for k, v in records.items():
            self.log(k, v, step)

    def running_mean(self, key: str, window: int = 100) -> float:
        vals = self._running.get(key, [])
        if not vals:
            return 0.0
        return float(sum(vals[-window:]) / min(len(vals), window))

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
