"""Orchestration: build scored projections for a draft season.

Wires Layers 1-5 together into a single ``ProjectionEngine`` that produces one
row per relevant player with: projected PPG (+ uncertainty band), projected
season points, injury status/availability, and static pre-draft VORP. The draft
assistant (Layer 6) consumes this.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .config import LeagueSettings
from .data.cache import Cache
from .data.nfl import NflData
from .features import build_player_seasons, build_training_frame, FEATURE_COLS
from .injury import InjuryClassifier
from .projection import ProjectionModel
from .valuation import static_vbd, season_points


@dataclass
class EngineArtifacts:
    projections: pd.DataFrame          # scored + valued player pool
    model: ProjectionModel
    train_frame: pd.DataFrame
    target_season: int


class ProjectionEngine:
    def __init__(self, league: LeagueSettings, cache: Optional[Cache] = None,
                 history_years: int = 6):
        self.league = league
        self.cache = cache or Cache()
        self.nfl = NflData(self.cache)
        self.history_years = history_years

    def build(self, target_season: int) -> EngineArtifacts:
        """Project ``target_season`` PPG using data through ``target_season-1``."""
        feat_seasons = list(range(target_season - self.history_years, target_season))
        player_seasons = build_player_seasons(self.nfl, feat_seasons,
                                              self.league.scoring)
        training = build_training_frame(player_seasons)

        # Train on all completed (features, next-year) pairs available.
        train = training.dropna(subset=["target_ppg"])
        model = ProjectionModel().fit(train)

        # Predict target season from the most recent completed season's features.
        base = player_seasons[player_seasons["season"] == target_season - 1].copy()
        preds = model.predict(base)
        preds = preds.dropna(subset=["proj_ppg"]).copy()

        preds["proj_points"] = season_points(preds["proj_ppg"])
        preds["proj_points_low"] = season_points(preds["proj_low"])
        preds["proj_points_high"] = season_points(preds["proj_high"])

        # Injury / availability annotation (Layer 5).
        injury = InjuryClassifier(self.nfl)
        preds = injury.annotate(preds, target_season, id_col="player_id")
        preds["proj_points_adj"] = preds["proj_points"] * preds["avail_mult"]

        # Static pre-draft VORP (Layer 4) on availability-adjusted points.
        valued = static_vbd(self.league, preds, value_col="proj_points_adj")

        keep = ["player_id", "player_name", "position", "team", "age", "games",
                "ppg", "proj_ppg", "proj_low", "proj_high",
                "proj_points", "proj_points_adj", "proj_points_low",
                "proj_points_high", "status", "avail_mult", "injury_detail",
                "replacement", "vorp"]
        valued = valued[[c for c in keep if c in valued.columns]]
        return EngineArtifacts(projections=valued, model=model,
                               train_frame=train, target_season=target_season)
