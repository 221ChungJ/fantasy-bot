"""Fantasy point calculation from raw box-score stats.

We deliberately compute points from raw stats rather than trusting the
pre-computed ``fantasy_points`` column, because (a) that column bakes in one
specific scoring system and (b) it does not even cover kickers. Computing our
own is what lets rankings respect the league's actual scoring settings.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

# raw stat column -> scoring key (linear terms)
_LINEAR = {
    "passing_yards": "pass_yd",
    "passing_tds": "pass_td",
    "passing_interceptions": "pass_int",
    "passing_2pt_conversions": "pass_2pt",
    "rushing_yards": "rush_yd",
    "rushing_tds": "rush_td",
    "rushing_2pt_conversions": "rush_2pt",
    "receptions": "rec",
    "receiving_yards": "rec_yd",
    "receiving_tds": "rec_td",
    "receiving_2pt_conversions": "rec_2pt",
}

_FUMBLE_COLS = ("sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost")

# kicker distance-bucket columns -> scoring key
_FG_MADE = {
    "fg_made_0_19": "fg_0_39",
    "fg_made_20_29": "fg_0_39",
    "fg_made_30_39": "fg_0_39",
    "fg_made_40_49": "fg_40_49",
    "fg_made_50_59": "fg_50",
    "fg_made_60_": "fg_50",
}


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index)


def fantasy_points(df: pd.DataFrame, scoring: Dict[str, float]) -> pd.Series:
    """Vectorised fantasy points for each row of a stats frame.

    Works on either weekly or season-aggregated raw stats.
    """
    pts = pd.Series(0.0, index=df.index)

    for raw, key in _LINEAR.items():
        w = scoring.get(key, 0.0)
        if w:
            pts = pts + _col(df, raw) * w

    # Fumbles lost (any source).
    fum = sum(_col(df, c) for c in _FUMBLE_COLS)
    pts = pts + fum * scoring.get("fum_lost", 0.0)

    # TE reception premium.
    te_bonus = scoring.get("te_rec_bonus", 0.0)
    if te_bonus and "position" in df.columns:
        is_te = (df["position"] == "TE").astype(float)
        pts = pts + is_te * _col(df, "receptions") * te_bonus

    # Kicking.
    for raw, key in _FG_MADE.items():
        w = scoring.get(key, 0.0)
        if w:
            pts = pts + _col(df, raw) * w
    pts = pts + _col(df, "pat_made") * scoring.get("pat", 0.0)
    pts = pts + _col(df, "pat_missed") * scoring.get("pat_miss", 0.0)
    pts = pts + _col(df, "fg_missed") * scoring.get("fg_miss", 0.0)

    return pts.astype(float)
