"""Layer 5 — injury / availability signal.

Priority-1 work from the plan: turn injury reports into a clean structured
status (Out / Doubtful / Questionable / Probable / Healthy) with an availability
multiplier, plus a practice-participation trend. This is a rule-based classifier
over the official report fields (high signal, low ambiguity) rather than an NLP
model trained on noisy free text — which is exactly the plan's guidance.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .data.nfl import NflData

# Availability multiplier applied to a season projection.
STATUS_MULTIPLIER = {
    "Out": 0.0,
    "IR": 0.0,
    "Doubtful": 0.25,
    "Questionable": 0.80,
    "Probable": 0.95,
    "Healthy": 1.0,
}

_REPORT_PATTERNS = [
    (re.compile(r"\b(out|inactive)\b", re.I), "Out"),
    (re.compile(r"\b(injured reserve|\bir\b|pup|reserve)\b", re.I), "IR"),
    (re.compile(r"\bdoubtful\b", re.I), "Doubtful"),
    (re.compile(r"\bquestionable\b", re.I), "Questionable"),
    (re.compile(r"\bprobable\b", re.I), "Probable"),
]

_PRACTICE_TREND = {
    "Did Not Participate In Practice": -1,
    "Limited Participation in Practice": 0,
    "Full Participation in Practice": 1,
}


def classify_status(report_status: Optional[str],
                    practice_status: Optional[str] = None) -> str:
    """Normalise a report row to one of the canonical statuses."""
    text = "" if report_status is None or (isinstance(report_status, float)
                                           and np.isnan(report_status)) else str(report_status)
    for pattern, label in _REPORT_PATTERNS:
        if pattern.search(text):
            return label
    # No explicit report status -> infer from practice participation.
    if practice_status and isinstance(practice_status, str):
        trend = _PRACTICE_TREND.get(practice_status)
        if trend == -1:
            return "Doubtful"
        if trend == 0:
            return "Questionable"
    return "Healthy"


def practice_trend(practice_status: Optional[str]) -> int:
    if not isinstance(practice_status, str):
        return 0
    return _PRACTICE_TREND.get(practice_status, 0)


@dataclass
class InjuryReport:
    status: str
    multiplier: float
    detail: str
    trend: int


class InjuryClassifier:
    def __init__(self, nfl: NflData):
        self.nfl = nfl

    def latest_reports(self, season: int) -> pd.DataFrame:
        """Most recent report per player for a season, classified."""
        try:
            inj = self.nfl.injuries([season])
        except Exception:
            return pd.DataFrame(columns=["gsis_id", "status", "multiplier",
                                         "detail", "trend", "week"])
        if inj.empty:
            return pd.DataFrame(columns=["gsis_id", "status", "multiplier",
                                         "detail", "trend", "week"])
        inj = inj.sort_values("week")
        latest = inj.groupby("gsis_id").tail(1).copy()

        statuses, mults, details, trends = [], [], [], []
        for _, row in latest.iterrows():
            st = classify_status(row.get("report_status"), row.get("practice_status"))
            statuses.append(st)
            mults.append(STATUS_MULTIPLIER.get(st, 1.0))
            inj_desc = row.get("report_primary_injury") or row.get("practice_primary_injury") or ""
            details.append(f"{st}"
                           + (f" ({inj_desc})" if isinstance(inj_desc, str) and inj_desc else ""))
            trends.append(practice_trend(row.get("practice_status")))

        latest["status"] = statuses
        latest["multiplier"] = mults
        latest["detail"] = details
        latest["trend"] = trends
        return latest[["gsis_id", "status", "multiplier", "detail", "trend", "week"]]

    def annotate(self, proj: pd.DataFrame, season: int,
                 id_col: str = "player_id") -> pd.DataFrame:
        """Attach status/multiplier to a projection frame (keyed by gsis id)."""
        reports = self.latest_reports(season)
        out = proj.merge(reports, left_on=id_col, right_on="gsis_id", how="left")
        out["status"] = out["status"].fillna("Healthy")
        out["avail_mult"] = out["multiplier"].fillna(1.0)
        out["injury_detail"] = out["detail"].fillna("Healthy")
        return out.drop(columns=["gsis_id", "multiplier", "detail", "week"],
                        errors="ignore")
