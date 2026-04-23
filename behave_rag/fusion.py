"""Fusion classifier: StandardScaler + LogisticRegression on 4-tuple.

Features: [s1_probe, s1_mahal, s2, s3]. Output: prob(poison).
Threshold calibrated to target FPR (default 5%).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_NAMES = ["s1_probe", "s1_mahal", "s2", "s3"]


@dataclass
class FusionArtifacts:
    pipeline: Pipeline
    threshold: float
    fpr_target: float
    val_metrics: dict


def build_pipeline(class_weight: str | dict = "balanced") -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=5000,
                    class_weight=class_weight,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def calibrate_threshold(
    y_val: np.ndarray, scores_val: np.ndarray, fpr_target: float = 0.05
) -> tuple[float, dict]:
    fpr, tpr, thresholds = roc_curve(y_val, scores_val)
    # choose threshold achieving fpr <= fpr_target with max tpr
    mask = fpr <= fpr_target
    if mask.sum() == 0:
        idx = int(np.argmin(fpr))
    else:
        idx = int(np.argmax(tpr * mask))
    thr = float(thresholds[idx])
    metrics = {
        "fpr_at_threshold": float(fpr[idx]),
        "tpr_at_threshold": float(tpr[idx]),
        "auc_proxy": float(np.trapz(tpr, fpr)),
    }
    return thr, metrics


def train_fusion(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    fpr_target: float = 0.05,
    class_weight: str | dict = "balanced",
) -> FusionArtifacts:
    pipe = build_pipeline(class_weight=class_weight)
    pipe.fit(X_train, y_train)
    scores_val = pipe.predict_proba(X_val)[:, 1]
    thr, metrics = calibrate_threshold(y_val, scores_val, fpr_target=fpr_target)
    return FusionArtifacts(
        pipeline=pipe, threshold=thr, fpr_target=fpr_target, val_metrics=metrics
    )


def score_fusion(artifacts: FusionArtifacts, X: np.ndarray) -> np.ndarray:
    return artifacts.pipeline.predict_proba(X)[:, 1]


def decide_fusion(artifacts: FusionArtifacts, X: np.ndarray) -> np.ndarray:
    return (score_fusion(artifacts, X) >= artifacts.threshold).astype(int)


def save_fusion(artifacts: FusionArtifacts, dir_path: str | Path) -> None:
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts.pipeline, dir_path / "fusion_pipeline.joblib")
    np.savez(
        dir_path / "fusion_meta.npz",
        threshold=artifacts.threshold,
        fpr_target=artifacts.fpr_target,
        **{f"val_{k}": v for k, v in artifacts.val_metrics.items()},
    )


def load_fusion(dir_path: str | Path) -> FusionArtifacts:
    dir_path = Path(dir_path)
    pipe = joblib.load(dir_path / "fusion_pipeline.joblib")
    meta = np.load(dir_path / "fusion_meta.npz")
    val_metrics = {k[4:]: float(meta[k]) for k in meta.files if k.startswith("val_")}
    return FusionArtifacts(
        pipeline=pipe,
        threshold=float(meta["threshold"]),
        fpr_target=float(meta["fpr_target"]),
        val_metrics=val_metrics,
    )
