"""nflverse ingestion via nflreadpy.

``nflreadpy`` is the actively-maintained successor to ``nfl_data_py`` (the
latter hard-pins pandas<2 / numpy<2 and no longer builds on modern setups). It
reads the exact same nflverse release data. All loaders return polars frames,
which we convert to pandas here so the rest of the codebase is pandas-only.
"""

from __future__ import annotations

from typing import Iterable, List

import pandas as pd

import nflreadpy as nfl

from .cache import Cache


def _to_pandas(obj) -> pd.DataFrame:
    return obj.to_pandas() if hasattr(obj, "to_pandas") else obj


class NflData:
    def __init__(self, cache: Cache | None = None):
        self.cache = cache or Cache()

    def weekly_stats(self, seasons: Iterable[int]) -> pd.DataFrame:
        seasons = sorted(set(int(s) for s in seasons))
        key = f"weekly_stats_{seasons[0]}_{seasons[-1]}"
        return self.cache.frame(
            key,
            lambda: _to_pandas(nfl.load_player_stats(seasons=seasons)),
            max_age=None,  # historical seasons are immutable; refresh manually
        )

    def players(self) -> pd.DataFrame:
        return self.cache.frame("players", lambda: _to_pandas(nfl.load_players()),
                                max_age=7 * 24 * 3600)

    def injuries(self, seasons: Iterable[int]) -> pd.DataFrame:
        seasons = sorted(set(int(s) for s in seasons))
        key = f"injuries_{seasons[0]}_{seasons[-1]}"
        # Current-season injury reports update frequently -> short max-age.
        return self.cache.frame(
            key,
            lambda: _to_pandas(nfl.load_injuries(seasons=seasons)),
            max_age=6 * 3600,
        )

    def snap_counts(self, seasons: Iterable[int]) -> pd.DataFrame:
        seasons = sorted(set(int(s) for s in seasons))
        key = f"snaps_{seasons[0]}_{seasons[-1]}"
        return self.cache.frame(
            key,
            lambda: _to_pandas(nfl.load_snap_counts(seasons=seasons)),
            max_age=None,
        )

    def ff_rankings(self) -> pd.DataFrame:
        """FantasyPros expert-consensus rankings (used as prior / ADP proxy)."""
        return self.cache.frame("ff_rankings", lambda: _to_pandas(nfl.load_ff_rankings()),
                                max_age=12 * 3600)

    def player_ids(self) -> pd.DataFrame:
        """Cross-ID map: gsis_id <-> sleeper_id <-> name, plus age."""
        return self.cache.frame("ff_playerids", lambda: _to_pandas(nfl.load_ff_playerids()),
                                max_age=24 * 3600)
