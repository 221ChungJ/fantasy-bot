"""Layer 2 — feature engineering.

Turns weekly box scores into a per-player-season feature table built on
*per-game rates* (not season totals, which reward volume/garbage time), plus
opportunity metrics (target share, air-yards share, WOPR, snap %), age, and
experience. Then it assembles the supervised learning frame that pairs a
player's season-S features with their season-(S+1) fantasy points per game.
"""

from __future__ import annotations

from datetime import date
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from .config import SKILL_POSITIONS
from .data.nfl import NflData
from .scoring import fantasy_points

# Per-game rate columns produced for each player-season.
RATE_COLS = [
    "pass_att_pg", "pass_yd_pg", "pass_td_pg", "pass_int_pg",
    "carries_pg", "rush_yd_pg", "rush_td_pg",
    "targets_pg", "rec_pg", "rec_yd_pg", "rec_td_pg",
]
OPPORTUNITY_COLS = ["target_share", "air_yards_share", "wopr", "snap_pct"]

# Prior-season (lag) signal — gives the model two years of history so it can
# regress a volatile single season toward the player's trend.
LAG_COLS = ["ppg_lag", "games_lag", "ppg_2yr"]

# Full feature vector fed to the projection model.
FEATURE_COLS = (["ppg", "games", "age", "years_exp"]
                + RATE_COLS + OPPORTUNITY_COLS + LAG_COLS)


def _age_at_season(birth_date: pd.Series, season: pd.Series) -> pd.Series:
    """Vectorised age (years) on Sept 1 of each row's season."""
    bd = pd.to_datetime(birth_date, errors="coerce")
    ref = pd.to_datetime(dict(year=pd.to_numeric(season, errors="coerce"),
                              month=9, day=1))
    return (ref - bd).dt.days / 365.25


def build_player_seasons(nfl: NflData, seasons: Iterable[int],
                         scoring: Dict[str, float]) -> pd.DataFrame:
    """One row per (player, season) with per-game rates + opportunity + fantasy PPG."""
    seasons = sorted(set(int(s) for s in seasons))
    weekly = nfl.weekly_stats(seasons)
    weekly = weekly[(weekly["season_type"] == "REG")
                    & (weekly["position"].isin(SKILL_POSITIONS))].copy()

    # Points for THIS league's scoring, per week, then summed.
    weekly["fpts"] = fantasy_points(weekly, scoring)

    sum_cols = {
        "attempts": "pass_att", "passing_yards": "pass_yd", "passing_tds": "pass_td",
        "passing_interceptions": "pass_int",
        "carries": "carries", "rushing_yards": "rush_yd", "rushing_tds": "rush_td",
        "targets": "targets", "receptions": "rec", "receiving_yards": "rec_yd",
        "receiving_tds": "rec_td", "fpts": "fpts",
    }
    for c in sum_cols:
        if c not in weekly.columns:
            weekly[c] = 0.0
        weekly[c] = pd.to_numeric(weekly[c], errors="coerce").fillna(0.0)

    grp = weekly.groupby(["player_id", "season"])
    agg = grp.agg(
        player_name=("player_display_name", "first"),
        position=("position", "first"),
        team=("team", "last"),
        games=("week", "nunique"),
        **{v: (k, "sum") for k, v in sum_cols.items()},
        target_share=("target_share", "mean"),
        air_yards_share=("air_yards_share", "mean"),
        wopr=("wopr", "mean"),
    ).reset_index()

    # Per-game rates.
    g = agg["games"].clip(lower=1)
    agg["ppg"] = agg["fpts"] / g
    for total, rate in [("pass_att", "pass_att_pg"), ("pass_yd", "pass_yd_pg"),
                        ("pass_td", "pass_td_pg"), ("pass_int", "pass_int_pg"),
                        ("carries", "carries_pg"), ("rush_yd", "rush_yd_pg"),
                        ("rush_td", "rush_td_pg"), ("targets", "targets_pg"),
                        ("rec", "rec_pg"), ("rec_yd", "rec_yd_pg"),
                        ("rec_td", "rec_td_pg")]:
        agg[rate] = agg[total] / g

    # Snap share from a separate feed (join on name+season; snaps has no gsis_id).
    snaps = _season_snap_pct(nfl, seasons)
    agg = agg.merge(snaps, on=["player_name", "season"], how="left")
    agg["snap_pct"] = agg["snap_pct"].fillna(0.0)

    # Age & experience from the players table.
    players = nfl.players()[["gsis_id", "birth_date", "rookie_season"]].copy()
    agg = agg.merge(players, left_on="player_id", right_on="gsis_id", how="left")
    agg["age"] = _age_at_season(agg["birth_date"], agg["season"])
    agg["years_exp"] = (agg["season"] - pd.to_numeric(agg["rookie_season"],
                                                       errors="coerce")).clip(lower=0)

    # Prior-season lag features (previous year's PPG / games, 2-yr blend).
    agg = agg.sort_values(["player_id", "season"])
    agg["ppg_lag"] = agg.groupby("player_id")["ppg"].shift(1)
    agg["games_lag"] = agg.groupby("player_id")["games"].shift(1)
    # 2-year games-weighted average PPG (falls back to current year when no lag).
    w_cur = agg["games"].clip(lower=1)
    w_lag = agg["games_lag"].fillna(0)
    agg["ppg_2yr"] = ((agg["ppg"] * w_cur + agg["ppg_lag"].fillna(0) * w_lag)
                      / (w_cur + w_lag)).fillna(agg["ppg"])
    agg["ppg_lag"] = agg["ppg_lag"].fillna(agg["ppg"])
    agg["games_lag"] = agg["games_lag"].fillna(0)

    # Sensible fills.
    agg["age"] = agg["age"].fillna(agg["age"].median())
    agg["years_exp"] = agg["years_exp"].fillna(0)
    for c in OPPORTUNITY_COLS:
        agg[c] = pd.to_numeric(agg[c], errors="coerce").fillna(0.0)

    return agg.drop(columns=["gsis_id", "birth_date", "rookie_season"], errors="ignore")


def _season_snap_pct(nfl: NflData, seasons: List[int]) -> pd.DataFrame:
    try:
        snaps = nfl.snap_counts(seasons)
    except Exception:
        return pd.DataFrame(columns=["player_name", "season", "snap_pct"])
    snaps = snaps[snaps["game_type"] == "REG"]
    out = (snaps.groupby(["player", "season"])["offense_pct"].mean()
           .reset_index().rename(columns={"player": "player_name",
                                          "offense_pct": "snap_pct"}))
    return out


def build_training_frame(player_seasons: pd.DataFrame) -> pd.DataFrame:
    """Pair season-S features with season-(S+1) PPG target (no lookahead)."""
    nxt = player_seasons[["player_id", "season", "ppg", "games"]].copy()
    nxt = nxt.rename(columns={"season": "prev_season", "ppg": "target_ppg",
                              "games": "target_games"})
    nxt["season"] = nxt["prev_season"]  # base season whose NEXT year we predict
    feat = player_seasons.copy()
    merged = feat.merge(
        nxt[["player_id", "prev_season", "target_ppg", "target_games"]],
        left_on=["player_id", "season"],
        right_on=["player_id", "prev_season"],
        how="left",
    )
    # target season = base season + 1; fetch it explicitly for clarity/backtest.
    tgt = player_seasons[["player_id", "season", "ppg"]].rename(
        columns={"season": "target_season", "ppg": "target_ppg2"})
    merged["target_season"] = merged["season"] + 1
    merged = merged.merge(tgt, on=["player_id", "target_season"], how="left")
    merged["target_ppg"] = merged["target_ppg2"]
    return merged.drop(columns=["prev_season", "target_ppg2"], errors="ignore")
