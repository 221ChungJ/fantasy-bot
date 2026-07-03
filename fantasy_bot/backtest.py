"""Layer 3 validation — walk-forward backtest vs a naive baseline.

Rule from the plan: train on years {..., N-1} to predict year N; never split
rows randomly across seasons (that leaks the future). For each target season T
we train only on pairs whose *target* season is <= T-1, predict T, and compare
against the dumb baseline "last year's per-game average". If the model can't
beat that baseline it isn't adding value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import SKILL_POSITIONS
from .projection import ProjectionModel


def _metrics(pred: np.ndarray, actual: np.ndarray) -> Dict[str, float]:
    err = pred - actual
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "corr": float(np.corrcoef(pred, actual)[0, 1]) if len(pred) > 2 else float("nan"),
        "n": int(len(pred)),
    }


@dataclass
class BacktestResult:
    per_season: List[dict] = field(default_factory=list)
    model_overall: Dict[str, float] = field(default_factory=dict)
    baseline_overall: Dict[str, float] = field(default_factory=dict)
    per_position: Dict[str, dict] = field(default_factory=dict)

    @property
    def beats_baseline(self) -> bool:
        return self.model_overall.get("mae", np.inf) < self.baseline_overall.get("mae", 0.0)


def walk_forward(training_frame: pd.DataFrame, min_weight_games: int = 4) -> BacktestResult:
    """Run walk-forward backtest.

    ``training_frame`` rows carry season-S features plus ``target_season`` (S+1)
    and ``target_ppg``. Only players who actually played the target season
    (target_ppg present) and had a meaningful sample in the feature season are
    evaluated.
    """
    df = training_frame.dropna(subset=["target_ppg"]).copy()
    df = df[df["games"] >= min_weight_games]
    target_seasons = sorted(df["target_season"].unique())

    all_pred, all_actual, all_base, all_pos = [], [], [], []
    per_season = []

    for T in target_seasons:
        train = df[df["target_season"] <= T - 1]
        test = df[df["target_season"] == T]
        if len(train) < 50 or test.empty:
            continue

        model = ProjectionModel().fit(train)
        preds = model.predict(test)
        preds = preds.dropna(subset=["proj_ppg"])
        if preds.empty:
            continue

        actual = preds["target_ppg"].to_numpy()
        model_pred = preds["proj_ppg"].to_numpy()
        baseline_pred = preds["ppg"].to_numpy()  # last year's PPG

        m = _metrics(model_pred, actual)
        b = _metrics(baseline_pred, actual)
        per_season.append({"season": int(T), "model": m, "baseline": b,
                           "delta_mae": b["mae"] - m["mae"]})

        all_pred.append(model_pred)
        all_actual.append(actual)
        all_base.append(baseline_pred)
        all_pos.append(preds["position"].to_numpy())

    if not all_pred:
        return BacktestResult()

    pred = np.concatenate(all_pred)
    actual = np.concatenate(all_actual)
    base = np.concatenate(all_base)
    pos = np.concatenate(all_pos)

    per_position = {}
    for p in SKILL_POSITIONS:
        mask = pos == p
        if mask.sum() > 2:
            per_position[p] = {"model": _metrics(pred[mask], actual[mask]),
                               "baseline": _metrics(base[mask], actual[mask])}

    return BacktestResult(
        per_season=per_season,
        model_overall=_metrics(pred, actual),
        baseline_overall=_metrics(base, actual),
        per_position=per_position,
    )
