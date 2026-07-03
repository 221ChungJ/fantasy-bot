"""Layer 6 — draft assistant / decision layer (+ Sleeper live sync).

Given the current draft-board state and your roster, recommend the best pick.
This is NOT raw value: a top RB is worth less to you if you already roster three
RBs and need a WR. Final score blends:

    score = dynamic_VORP  x  positional_need  x  availability

and we surface the "why" (projection, scarcity, need) so a human can override.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd

from .config import LeagueSettings, FLEX_POSITIONS, SUPERFLEX_POSITIONS
from .data.nfl import NflData
from .data.sleeper import SleeperClient
from .valuation import dynamic_vorp


# --------------------------------------------------------------------------
# Draft state
# --------------------------------------------------------------------------
@dataclass
class DraftState:
    league: LeagueSettings
    drafted_ids: Set[str] = field(default_factory=set)     # gsis ids taken (anyone)
    my_ids: List[str] = field(default_factory=list)        # gsis ids on my roster
    pick_no: int = 1
    roster_known: bool = True   # False when we can't identify which picks are mine

    def my_position_counts(self, proj: pd.DataFrame) -> Dict[str, int]:
        mine = proj[proj["player_id"].isin(self.my_ids)]
        return mine["position"].value_counts().to_dict()


# --------------------------------------------------------------------------
# Need model
# --------------------------------------------------------------------------
# Sensible bench depth worth carrying at each position, on top of starters +
# flex capacity. Beyond (starters + flex + this), a position is saturated and
# extra bodies are near-worthless -> the multiplier is crushed. This is what
# stops the assistant recommending, e.g., a 3rd QB in a 1-QB league.
BENCH_ALLOWANCE = {"QB": 1, "RB": 4, "WR": 4, "TE": 1, "K": 0, "DST": 0}


def positional_need(league: LeagueSettings, counts: Dict[str, int]) -> Dict[str, float]:
    """Multiplier per position given how many I already roster.

    Tiers:
      * open starter slot           -> 1.30  (fill lineups first)
      * fills an open flex/superflex -> 1.10
      * useful bench depth           -> gentle taper (0.6 -> 0.1)
      * saturated (>= position cap)  -> 0.05  (effectively "don't draft more")
    """
    roster = league.roster
    flex_pos = SUPERFLEX_POSITIONS if league.superflex() else FLEX_POSITIONS
    starters = roster.starters()
    flex_total = roster.FLEX + roster.SUPERFLEX

    # Flex slots already consumed by surplus bodies at flex-eligible positions.
    flex_surplus = sum(max(counts.get(p, 0) - starters.get(p, 0), 0) for p in flex_pos)
    flex_open = max(flex_total - flex_surplus, 0)

    need = {}
    for pos in ("QB", "RB", "WR", "TE", "K", "DST"):
        have = counts.get(pos, 0)
        dedicated = starters.get(pos, 0)
        open_starter = max(dedicated - have, 0)
        flex_eligible = pos in flex_pos and flex_total > 0

        # Maximum useful number of this position to roster.
        cap = dedicated + BENCH_ALLOWANCE.get(pos, 0)
        if flex_eligible:
            cap += flex_total

        if open_starter > 0:
            mult = 1.30
        elif flex_eligible and flex_open > 0:
            mult = 1.10
        elif have >= cap:
            mult = 0.05
        else:
            over = have - dedicated          # bodies beyond dedicated starters
            mult = max(0.6 - 0.2 * over, 0.1)
        need[pos] = mult
    return need


# --------------------------------------------------------------------------
# Recommender
# --------------------------------------------------------------------------
@dataclass
class Recommendation:
    board: pd.DataFrame     # ranked available players with scores + reasons

    def top(self, n: int = 10) -> pd.DataFrame:
        return self.board.head(n)


class DraftAssistant:
    def __init__(self, league: LeagueSettings, projections: pd.DataFrame):
        self.league = league
        self.proj = projections.copy()

    def recommend(self, state: DraftState) -> Recommendation:
        # Dynamic VORP over the available pool (Layer 4, draft-aware).
        avail = dynamic_vorp(self.league, self.proj, state.drafted_ids,
                             value_col="proj_points_adj", id_col="player_id")

        counts = state.my_position_counts(self.proj)
        need = positional_need(self.league, counts)
        avail["need_mult"] = avail["position"].map(need).fillna(1.0)

        # Score in cross-position VORP space (comparable QB-to-RB). We do NOT add
        # a raw-points term here: that would systematically favour high-scoring
        # positions (QBs) regardless of scarcity. Below-replacement players get
        # base 0 and are ordered by their raw VORP as a tiebreaker.
        avail["score"] = avail["vorp"].clip(lower=0) * avail["need_mult"]

        avail = avail.sort_values(["score", "vorp"], ascending=False)
        avail["reason"] = avail.apply(lambda r: self._why(r, counts), axis=1)
        return Recommendation(board=avail)

    def _why(self, row: pd.Series, counts: Dict[str, int]) -> str:
        pos = row["position"]
        have = counts.get(pos, 0)
        need_txt = {1.30: "starter need", 1.10: "flex depth",
                    0.05: "SATURATED"}.get(round(row["need_mult"], 2), "depth/bench")
        scarce = int(row.get("pos_above_replacement", 0))
        st = row.get("status", "Healthy")
        st_txt = "" if st == "Healthy" else f", {st}"
        return (f"{pos}{have + 1} · {need_txt} · {scarce} {pos}s left above repl"
                f" · proj {row['proj_ppg']:.1f} ppg{st_txt}")


# --------------------------------------------------------------------------
# Sleeper live sync
# --------------------------------------------------------------------------
class SleeperDraftSync:
    """Maps a live Sleeper draft onto our gsis-id-based projection pool."""

    def __init__(self, sleeper: SleeperClient, nfl: NflData):
        self.sleeper = sleeper
        self.nfl = nfl
        self._sleeper_to_gsis = self._build_id_map()

    def _build_id_map(self) -> Dict[str, str]:
        ids = self.nfl.player_ids()
        m: Dict[str, str] = {}
        for _, r in ids.iterrows():
            sid, gsis = r.get("sleeper_id"), r.get("gsis_id")
            if pd.notna(sid) and isinstance(gsis, str) and gsis:
                # sleeper_id comes through as float in the crosswalk
                m[str(int(sid))] = gsis
        return m

    def resolve_gsis(self, sleeper_player_id: str, sleeper_players: dict) -> Optional[str]:
        if sleeper_player_id in self._sleeper_to_gsis:
            return self._sleeper_to_gsis[sleeper_player_id]
        # Fallback: Sleeper's own player metadata sometimes carries gsis_id.
        meta = sleeper_players.get(sleeper_player_id, {}) or {}
        gsis = meta.get("gsis_id")
        return gsis or None

    def pull_state(self, draft_id: str, league: LeagueSettings,
                   my_slot: Optional[int] = None,
                   my_user_id: Optional[str] = None) -> DraftState:
        picks = self.sleeper.draft_picks(draft_id, live=True)
        sleeper_players = self.sleeper.players()

        drafted_ids: Set[str] = set()
        my_ids: List[str] = []
        for p in picks:
            gsis = self.resolve_gsis(str(p.get("player_id")), sleeper_players)
            if not gsis:
                continue
            drafted_ids.add(gsis)
            # A pick is "mine" if it matches my draft slot OR my user id.
            mine = False
            if my_slot is not None and int(p.get("draft_slot", -1)) == int(my_slot):
                mine = True
            if my_user_id is not None and str(p.get("picked_by")) == str(my_user_id):
                mine = True
            if mine:
                my_ids.append(gsis)

        return DraftState(league=league, drafted_ids=drafted_ids, my_ids=my_ids,
                          pick_no=len(picks) + 1,
                          roster_known=(my_slot is not None or my_user_id is not None))

    @staticmethod
    def infer_slot(draft: dict, user_id: str) -> Optional[int]:
        order = (draft or {}).get("draft_order") or {}
        slot = order.get(user_id)
        return int(slot) if slot is not None else None
