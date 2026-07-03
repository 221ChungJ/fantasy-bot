"""Layer 3 — projection model.

Predicts next-season fantasy points per game, per position, and returns an
uncertainty band (not just a point estimate). The mean is a gradient-boosted
regressor; the band comes from quantile-loss GBMs (p10 / p90). Falls back to a
ridge/linear model when a position has too little data.

Deliberately simple and honest: the model only sees pre-season-N information
(season N-1 rates, age, experience), so it can be validated with a proper
walk-forward backtest (see backtest.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SKILL_POSITIONS
from .features import FEATURE_COLS

LOW_Q, HIGH_Q = 0.10, 0.90
_MIN_ROWS_GBM = 60  # below this, a GBM overfits; use ridge instead


@dataclass
class PositionModel:
    position: str
    mean_model: object
    low_model: Optional[object]
    high_model: Optional[object]
    resid_std: float
    n_train: int
    features: List[str]

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        Xv = X[self.features].astype(float).fillna(0.0)
        mean = np.clip(self.mean_model.predict(Xv), 0.0, None)
        if self.low_model is not None and self.high_model is not None:
            low = self.low_model.predict(Xv)
            high = self.high_model.predict(Xv)
        else:
            # Gaussian band from residual std.
            low = mean - 1.28 * self.resid_std
            high = mean + 1.28 * self.resid_std
        low = np.clip(np.minimum(low, mean), 0.0, None)
        high = np.clip(np.maximum(high, mean), 0.0, None)
        return pd.DataFrame({"proj_ppg": mean, "proj_low": low, "proj_high": high},
                            index=X.index)


def _make_mean(n_rows: int):
    if n_rows >= _MIN_ROWS_GBM:
        return GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                         learning_rate=0.03, subsample=0.8,
                                         random_state=0)
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=5.0))])


def _make_quantile(alpha: float, n_rows: int):
    if n_rows >= _MIN_ROWS_GBM:
        return GradientBoostingRegressor(loss="quantile", alpha=alpha,
                                         n_estimators=300, max_depth=3,
                                         learning_rate=0.03, subsample=0.8,
                                         random_state=0)
    return None


class ProjectionModel:
    """One model per position; shared feature vector."""

    def __init__(self, features: List[str] = None):
        self.features = features or FEATURE_COLS
        self.models: Dict[str, PositionModel] = {}

    def fit(self, train: pd.DataFrame) -> "ProjectionModel":
        train = train.dropna(subset=["target_ppg"])
        for pos in SKILL_POSITIONS:
            sub = train[train["position"] == pos]
            if len(sub) < 15:
                continue
            X = sub[self.features].astype(float).fillna(0.0)
            y = sub["target_ppg"].astype(float)
            n = len(sub)

            mean_model = _make_mean(n)
            mean_model.fit(X, y)
            resid_std = float(np.std(y - mean_model.predict(X)))

            low_model = _make_quantile(LOW_Q, n)
            high_model = _make_quantile(HIGH_Q, n)
            if low_model is not None:
                low_model.fit(X, y)
                high_model.fit(X, y)

            self.models[pos] = PositionModel(
                position=pos, mean_model=mean_model, low_model=low_model,
                high_model=high_model, resid_std=resid_std, n_train=n,
                features=self.features,
            )
        return self

    def predict(self, feats: pd.DataFrame) -> pd.DataFrame:
        out = []
        for pos, pm in self.models.items():
            sub = feats[feats["position"] == pos]
            if sub.empty:
                continue
            preds = pm.predict(sub)
            block = sub.copy()
            block[["proj_ppg", "proj_low", "proj_high"]] = preds
            out.append(block)
        if not out:
            return feats.assign(proj_ppg=np.nan, proj_low=np.nan, proj_high=np.nan)
        return pd.concat(out, axis=0)
