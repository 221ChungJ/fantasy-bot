"""League configuration: scoring settings and roster requirements.

These drive every downstream layer. Valuation (VBD) is meaningless without the
league's actual roster requirements, and projections must be scored with the
league's actual scoring settings (PPR vs standard vs half, TE premium, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict

# Offensive positions the projection model handles.
SKILL_POSITIONS = ("QB", "RB", "WR", "TE")
# Positions that can fill a standard FLEX slot.
FLEX_POSITIONS = ("RB", "WR", "TE")
# Positions that can fill a SUPERFLEX slot.
SUPERFLEX_POSITIONS = ("QB", "RB", "WR", "TE")


def default_scoring() -> Dict[str, float]:
    """Sleeper-aligned standard (non-PPR) scoring baseline."""
    return {
        # Passing
        "pass_yd": 0.04,          # 1 pt / 25 yards
        "pass_td": 4.0,
        "pass_int": -1.0,
        "pass_2pt": 2.0,
        # Rushing
        "rush_yd": 0.1,           # 1 pt / 10 yards
        "rush_td": 6.0,
        "rush_2pt": 2.0,
        # Receiving
        "rec": 0.0,               # PPR knob: 0 std / 0.5 half / 1.0 full
        "rec_yd": 0.1,
        "rec_td": 6.0,
        "rec_2pt": 2.0,
        "te_rec_bonus": 0.0,      # extra points per reception for TE (TE premium)
        # Misc
        "fum_lost": -2.0,
        # Kicking (distance buckets)
        "pat": 1.0,
        "pat_miss": -1.0,
        "fg_0_39": 3.0,
        "fg_40_49": 4.0,
        "fg_50": 5.0,
        "fg_miss": -1.0,
    }


@dataclass
class RosterSlots:
    """Starting-lineup requirements plus bench size, per team."""

    QB: int = 1
    RB: int = 2
    WR: int = 2
    TE: int = 1
    FLEX: int = 1          # RB/WR/TE
    SUPERFLEX: int = 0     # QB/RB/WR/TE
    K: int = 1
    DST: int = 1
    BENCH: int = 6

    def starters(self) -> Dict[str, int]:
        return {"QB": self.QB, "RB": self.RB, "WR": self.WR, "TE": self.TE,
                "K": self.K, "DST": self.DST}

    def total_per_team(self) -> int:
        return (self.QB + self.RB + self.WR + self.TE + self.FLEX
                + self.SUPERFLEX + self.K + self.DST + self.BENCH)


@dataclass
class LeagueSettings:
    name: str = "Standard 12-team"
    teams: int = 12
    scoring: Dict[str, float] = field(default_factory=default_scoring)
    roster: RosterSlots = field(default_factory=RosterSlots)

    # ---- presets -------------------------------------------------------
    @classmethod
    def preset(cls, kind: str = "ppr", teams: int = 12, **roster_kwargs) -> "LeagueSettings":
        kind = kind.lower()
        scoring = default_scoring()
        if kind in ("ppr", "full", "full_ppr"):
            scoring["rec"] = 1.0
            name = f"{teams}-team PPR"
        elif kind in ("half", "half_ppr", "halfppr"):
            scoring["rec"] = 0.5
            name = f"{teams}-team Half-PPR"
        elif kind in ("std", "standard", "non_ppr"):
            scoring["rec"] = 0.0
            name = f"{teams}-team Standard"
        elif kind in ("te_premium", "tep"):
            scoring["rec"] = 1.0
            scoring["te_rec_bonus"] = 0.5
            name = f"{teams}-team PPR (TE premium)"
        else:
            raise ValueError(f"unknown scoring preset: {kind!r}")
        return cls(name=name, teams=teams, scoring=scoring,
                   roster=RosterSlots(**roster_kwargs))

    # ---- Sleeper interop ----------------------------------------------
    @classmethod
    def from_sleeper(cls, league: dict) -> "LeagueSettings":
        """Build settings from a Sleeper ``/league/{id}`` payload."""
        settings = league.get("settings", {}) or {}
        teams = int(settings.get("num_teams") or league.get("total_rosters") or 12)

        # Roster positions is a flat list like ["QB","RB","RB","WR","WR","TE","FLEX","K","DEF","BN",...]
        positions = league.get("roster_positions", []) or []
        counts: Dict[str, int] = {}
        for p in positions:
            counts[p] = counts.get(p, 0) + 1
        roster = RosterSlots(
            QB=counts.get("QB", 0),
            RB=counts.get("RB", 0),
            WR=counts.get("WR", 0),
            TE=counts.get("TE", 0),
            FLEX=counts.get("FLEX", 0) + counts.get("WRRB_FLEX", 0) + counts.get("REC_FLEX", 0),
            SUPERFLEX=counts.get("SUPER_FLEX", 0),
            K=counts.get("K", 0),
            DST=counts.get("DEF", 0) + counts.get("DST", 0),
            BENCH=counts.get("BN", 0),
        )

        scoring = default_scoring()
        s = league.get("scoring_settings", {}) or {}
        # Map Sleeper scoring keys onto ours where present.
        mapping = {
            "pass_yd": "pass_yd", "pass_td": "pass_td", "pass_int": "pass_int",
            "pass_2pt": "pass_2pt",
            "rush_yd": "rush_yd", "rush_td": "rush_td", "rush_2pt": "rush_2pt",
            "rec": "rec", "rec_yd": "rec_yd", "rec_td": "rec_td", "rec_2pt": "rec_2pt",
            "fum_lost": "fum_lost",
            "xpm": "pat", "xpmiss": "pat_miss",
        }
        for sk, ok in mapping.items():
            if sk in s:
                scoring[ok] = float(s[sk])
        # TE premium in Sleeper is expressed as bonus_rec_te.
        if "bonus_rec_te" in s:
            scoring["te_rec_bonus"] = float(s["bonus_rec_te"])
        # Field goals: Sleeper splits by distance (fgm_0_19 ... fgm_50p).
        fg_short = [s.get(k) for k in ("fgm_0_19", "fgm_20_29", "fgm_30_39") if k in s]
        if fg_short:
            scoring["fg_0_39"] = float(sum(fg_short) / len(fg_short))
        if "fgm_40_49" in s:
            scoring["fg_40_49"] = float(s["fgm_40_49"])
        if "fgm_50p" in s:
            scoring["fg_50"] = float(s["fgm_50p"])
        if "fgmiss" in s:
            scoring["fg_miss"] = float(s["fgmiss"])

        return cls(name=league.get("name", "Sleeper league"),
                   teams=teams, scoring=scoring, roster=roster)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def superflex(self) -> bool:
        return self.roster.SUPERFLEX > 0
