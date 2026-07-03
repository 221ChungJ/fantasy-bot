"""Layer 4 — valuation (VBD / VORP).

Point projections can't be compared across positions ("is this WR better than
that RB?"). Value Over Replacement fixes that by subtracting the projected
output of a "replacement-level" player at each position, where replacement
level is defined by the league's *actual* roster requirements.

Two modes:
  * static_vbd     — pre-draft replacement levels from roster math (rankings)
  * dynamic_vorp   — replacement recomputed over the *remaining* pool as the
                     draft progresses, so a run on a position raises its
                     replacement bar and correctly deflates what's left.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set

import numpy as np
import pandas as pd

from .config import LeagueSettings, FLEX_POSITIONS, SUPERFLEX_POSITIONS

GAMES_PER_SEASON = 17


def season_points(proj_ppg: pd.Series, games: float = GAMES_PER_SEASON) -> pd.Series:
    return proj_ppg * games


def _flex_positions(league: LeagueSettings):
    return SUPERFLEX_POSITIONS if league.superflex() else FLEX_POSITIONS


def replacement_ranks(league: LeagueSettings, proj: pd.DataFrame,
                      value_col: str = "proj_points") -> Dict[str, int]:
    """How many players at each position are "starters" league-wide.

    Dedicated starter slots first, then FLEX/SUPERFLEX slots allocated greedily
    to the best remaining RB/WR/TE (and QB in superflex) by projection. The
    resulting count per position is that position's replacement rank.
    """
    teams = league.teams
    starters = league.roster.starters()
    ranks = {pos: teams * n for pos, n in starters.items()}

    flex_slots = teams * (league.roster.FLEX + league.roster.SUPERFLEX)
    flex_pos = _flex_positions(league)
    if flex_slots > 0:
        # Candidates: players beyond each position's dedicated starters.
        pool = []
        for pos in flex_pos:
            sub = proj[proj["position"] == pos].sort_values(value_col, ascending=False)
            dedicated = ranks.get(pos, 0)
            leftovers = sub.iloc[dedicated:][["position", value_col]]
            pool.append(leftovers)
        if pool:
            pool = pd.concat(pool).sort_values(value_col, ascending=False)
            for pos in pool["position"].head(flex_slots):
                ranks[pos] = ranks.get(pos, 0) + 1
    return ranks


def _replacement_value(sub: pd.DataFrame, rank: int, value_col: str) -> float:
    """Projected value of the player at ``rank`` (1-based) in a sorted position."""
    s = sub[value_col].sort_values(ascending=False).to_numpy()
    if len(s) == 0:
        return 0.0
    idx = min(max(rank, 1), len(s)) - 1
    return float(s[idx])


def static_vbd(league: LeagueSettings, proj: pd.DataFrame,
               value_col: str = "proj_points") -> pd.DataFrame:
    """Pre-draft VORP for the full player pool (used for base rankings)."""
    proj = proj.copy()
    if value_col not in proj.columns:
        proj[value_col] = season_points(proj["proj_ppg"])
    ranks = replacement_ranks(league, proj, value_col)
    repl = {}
    for pos, rank in ranks.items():
        repl[pos] = _replacement_value(proj[proj["position"] == pos], rank, value_col)
    proj["replacement"] = proj["position"].map(repl).fillna(0.0)
    proj["vorp"] = proj[value_col] - proj["replacement"]
    return proj.sort_values("vorp", ascending=False)


def dynamic_vorp(league: LeagueSettings, proj: pd.DataFrame,
                 drafted_ids: Set[str], value_col: str = "proj_points",
                 id_col: str = "player_id") -> pd.DataFrame:
    """VORP over the *available* pool given who's already been drafted.

    Replacement level for a position = the projected value of the player at the
    "remaining league demand" rank among still-available players. Remaining
    demand = league-wide starter slots at that position minus players already
    drafted there. This is what makes a position-run correctly depress the value
    of the leftovers.
    """
    proj = proj.copy()
    if value_col not in proj.columns:
        proj[value_col] = season_points(proj["proj_ppg"])

    drafted_ids = set(drafted_ids)
    drafted_mask = proj[id_col].isin(drafted_ids)
    drafted_by_pos = proj[drafted_mask]["position"].value_counts().to_dict()

    base_ranks = replacement_ranks(league, proj, value_col)
    avail = proj[~drafted_mask].copy()

    repl = {}
    for pos, base_rank in base_ranks.items():
        remaining_demand = max(base_rank - drafted_by_pos.get(pos, 0), 1)
        repl[pos] = _replacement_value(avail[avail["position"] == pos],
                                       remaining_demand, value_col)
    avail["replacement"] = avail["position"].map(repl).fillna(0.0)
    avail["vorp"] = avail[value_col] - avail["replacement"]
    # Scarcity: how many available players remain above replacement at the pos.
    above = (avail.assign(_pos=avail["position"])
             .groupby("_pos")["vorp"].transform(lambda s: (s > 0).sum()))
    avail["pos_above_replacement"] = above
    return avail.sort_values("vorp", ascending=False)
