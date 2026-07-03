"""Sleeper API client (live draft state, league settings).

Endpoints used (all public, no auth):
  GET /v1/state/nfl
  GET /v1/league/{league_id}
  GET /v1/draft/{draft_id}
  GET /v1/draft/{draft_id}/picks
  GET /v1/players/nfl        (large ~5MB blob, cached aggressively)
"""

from __future__ import annotations

from typing import List, Optional

import requests

from .cache import Cache

BASE = "https://api.sleeper.app/v1"


class SleeperClient:
    def __init__(self, cache: Cache | None = None, timeout: float = 15.0):
        self.cache = cache or Cache()
        self.timeout = timeout
        self._session = requests.Session()

    def _get(self, path: str):
        resp = self._session.get(f"{BASE}/{path.lstrip('/')}", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    # ---- reference / league -------------------------------------------
    def nfl_state(self) -> dict:
        return self.cache.json("sleeper_state", lambda: self._get("state/nfl"),
                               max_age=3600)

    def league(self, league_id: str) -> dict:
        return self.cache.json(f"sleeper_league_{league_id}",
                               lambda: self._get(f"league/{league_id}"), max_age=3600)

    def players(self) -> dict:
        """Full NFL player dictionary keyed by Sleeper player_id."""
        return self.cache.json("sleeper_players", lambda: self._get("players/nfl"),
                               max_age=24 * 3600)

    # ---- draft (live) --------------------------------------------------
    def draft(self, draft_id: str, live: bool = True) -> dict:
        # Draft metadata rarely changes; short age is fine.
        return self.cache.json(f"sleeper_draft_{draft_id}",
                               lambda: self._get(f"draft/{draft_id}"),
                               max_age=0 if live else 3600)

    def draft_picks(self, draft_id: str, live: bool = True) -> List[dict]:
        # When live=True we bypass the cache (max_age=0) so polling reflects
        # picks the instant they happen.
        return self.cache.json(f"sleeper_draft_picks_{draft_id}",
                               lambda: self._get(f"draft/{draft_id}/picks"),
                               max_age=0 if live else 30)

    def user_drafts(self, user_id: str, season: str, sport: str = "nfl") -> List[dict]:
        return self._get(f"user/{user_id}/drafts/{sport}/{season}")

    def user(self, username_or_id: str) -> dict:
        """Resolve a Sleeper username (or id) to a user object with ``user_id``."""
        return self.cache.json(f"sleeper_user_{username_or_id}",
                               lambda: self._get(f"user/{username_or_id}"),
                               max_age=24 * 3600)
