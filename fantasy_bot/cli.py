"""Layer 7 — command line interface.

Commands:
  rankings   Build static VBD/VORP rankings for a league's settings.
  backtest   Walk-forward backtest of the projection model vs a naive baseline.
  draft      Live Sleeper draft sync with dynamic, need-aware recommendations.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

import pandas as pd
from rich.console import Console
from rich.table import Table

from .config import LeagueSettings
from .data.cache import Cache
from .data.nfl import NflData
from .data.sleeper import SleeperClient
from .draft import DraftAssistant, DraftState, SleeperDraftSync
from .engine import ProjectionEngine
from .backtest import walk_forward

console = Console()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _league_from_args(args, sleeper: Optional[SleeperClient] = None) -> LeagueSettings:
    if getattr(args, "league_id", None):
        sleeper = sleeper or SleeperClient(Cache())
        payload = sleeper.league(args.league_id)
        league = LeagueSettings.from_sleeper(payload)
        console.print(f"[dim]Loaded league settings from Sleeper: {league.name} "
                      f"({league.teams} teams, rec={league.scoring['rec']})[/dim]")
        return league
    return LeagueSettings.preset(args.scoring, teams=args.teams)


def _default_season(cache: Cache) -> int:
    try:
        state = SleeperClient(cache).nfl_state()
        return int(state.get("season"))
    except Exception:
        import datetime
        return datetime.date.today().year


def _fmt(x, nd=1):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


# --------------------------------------------------------------------------
# rankings
# --------------------------------------------------------------------------
def cmd_rankings(args):
    cache = Cache()
    league = _league_from_args(args)
    season = args.season or _default_season(cache)
    console.print(f"[bold]Building {season} projections + VORP for {league.name}[/bold]")

    engine = ProjectionEngine(league, cache)
    art = engine.build(season)
    board = art.projections
    if args.position:
        board = board[board["position"] == args.position.upper()]

    table = Table(title=f"{league.name} — {season} VORP rankings (top {args.top})")
    for col in ["#", "Player", "Pos", "Age", "Proj PPG", "Band", "Season Pts",
                "VORP", "Status"]:
        table.add_column(col, justify="right" if col not in ("Player", "Pos", "Status")
                         else "left")
    for i, (_, r) in enumerate(board.head(args.top).iterrows(), 1):
        band = f"{_fmt(r['proj_low'])}-{_fmt(r['proj_high'])}"
        table.add_row(str(i), r["player_name"], r["position"], _fmt(r["age"], 0),
                      _fmt(r["proj_ppg"]), band, _fmt(r["proj_points_adj"], 0),
                      _fmt(r["vorp"], 0),
                      r.get("status", "Healthy"))
    console.print(table)


# --------------------------------------------------------------------------
# backtest
# --------------------------------------------------------------------------
def cmd_backtest(args):
    cache = Cache()
    league = _league_from_args(args)
    season = args.season or _default_season(cache)
    console.print(f"[bold]Walk-forward backtest ({league.name}), "
                  f"features through {season - 1}[/bold]")

    engine = ProjectionEngine(league, cache, history_years=args.history)
    from .features import build_player_seasons, build_training_frame
    ps = build_player_seasons(engine.nfl, range(season - args.history, season),
                              league.scoring)
    training = build_training_frame(ps)
    res = walk_forward(training)

    if not res.per_season:
        console.print("[red]Not enough history for a backtest.[/red]")
        return

    t = Table(title="Per-season: model vs naive baseline (last-year PPG)")
    for c in ["Target season", "n", "Model MAE", "Baseline MAE", "Δ MAE", "Model corr"]:
        t.add_column(c, justify="right")
    for row in res.per_season:
        t.add_row(str(row["season"]), str(row["model"]["n"]),
                  _fmt(row["model"]["mae"], 2), _fmt(row["baseline"]["mae"], 2),
                  _fmt(row["delta_mae"], 2), _fmt(row["model"]["corr"], 2))
    console.print(t)

    pt = Table(title="Overall by position")
    for c in ["Pos", "Model MAE", "Baseline MAE", "Model corr"]:
        pt.add_column(c, justify="right")
    for pos, d in res.per_position.items():
        pt.add_row(pos, _fmt(d["model"]["mae"], 2), _fmt(d["baseline"]["mae"], 2),
                   _fmt(d["model"]["corr"], 2))
    console.print(pt)

    mo, bo = res.model_overall, res.baseline_overall
    verdict = "[green]MODEL BEATS BASELINE[/green]" if res.beats_baseline \
        else "[red]model does NOT beat baseline[/red]"
    console.print(f"\nOverall  model MAE={_fmt(mo['mae'],3)}  "
                  f"baseline MAE={_fmt(bo['mae'],3)}  "
                  f"(n={mo['n']})  ->  {verdict}")


# --------------------------------------------------------------------------
# draft
# --------------------------------------------------------------------------
def _render_board(rec, state, league, top):
    counts = state.my_position_counts(rec.board)
    roster_txt = " ".join(f"{p}:{c}" for p, c in sorted(counts.items())) or "empty"
    console.rule(f"Pick #{state.pick_no}  ·  my roster: {roster_txt}  ·  "
                 f"{len(state.drafted_ids)} drafted")
    if not state.roster_known:
        console.print("[bold yellow]⚠ Your team is unknown — pass --slot or "
                      "--user-id/--username. Without it, need-based advice is OFF "
                      "and the board is raw best-available (it may keep suggesting "
                      "the same position, e.g. QBs).[/bold yellow]")

    table = Table(title="Best available (VORP × need × availability)")
    for c in ["#", "Player", "Pos", "Team", "Proj PPG", "VORP", "Score", "Why"]:
        table.add_column(c, justify="left" if c in ("Player", "Why", "Pos", "Team")
                         else "right")
    for i, (_, r) in enumerate(rec.top(top).iterrows(), 1):
        table.add_row(str(i), r["player_name"], r["position"], str(r.get("team", "")),
                      _fmt(r["proj_ppg"]), _fmt(r["vorp"], 0), _fmt(r["score"], 0),
                      r["reason"])
    console.print(table)


def cmd_draft(args):
    cache = Cache()
    sleeper = SleeperClient(cache)
    league = _league_from_args(args, sleeper)
    season = args.season or _default_season(cache)

    console.print(f"[bold]Preparing draft board for {season}…[/bold]")
    engine = ProjectionEngine(league, cache)
    art = engine.build(season)
    assistant = DraftAssistant(league, art.projections)

    nfl = NflData(cache)
    sync = SleeperDraftSync(sleeper, nfl)

    # Resolve who "I" am so the assistant can track my roster and needs.
    my_user_id = args.user_id
    if my_user_id is None and args.username:
        try:
            my_user_id = str(sleeper.user(args.username).get("user_id"))
            console.print(f"[dim]Resolved '{args.username}' -> user_id {my_user_id}[/dim]")
        except Exception:
            console.print(f"[yellow]Could not resolve username '{args.username}'.[/yellow]")

    my_slot = args.slot
    if my_slot is None and my_user_id:
        draft_meta = sleeper.draft(args.draft_id, live=True)
        my_slot = SleeperDraftSync.infer_slot(draft_meta, my_user_id)
        if my_slot:
            console.print(f"[dim]Resolved your draft slot: {my_slot}[/dim]")

    if my_slot is None and my_user_id is None:
        console.print("[bold yellow]No --slot / --user-id / --username given: "
                      "the assistant cannot track your roster, so recommendations "
                      "will be raw best-available.[/bold yellow]")

    def pull():
        return sync.pull_state(args.draft_id, league, my_slot=my_slot,
                               my_user_id=my_user_id)

    if args.watch:
        console.print("[dim]Watching draft — Ctrl+C to stop.[/dim]")
        last = -1
        try:
            while True:
                state = pull()
                if len(state.drafted_ids) != last:
                    last = len(state.drafted_ids)
                    _render_board(assistant.recommend(state), state, league, args.top)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            console.print("\n[dim]Stopped.[/dim]")
    else:
        state = pull()
        _render_board(assistant.recommend(state), state, league, args.top)


# --------------------------------------------------------------------------
# arg parsing
# --------------------------------------------------------------------------
def _add_league_args(p):
    p.add_argument("--scoring", default="ppr",
                   help="ppr | half | standard | te_premium (ignored if --league-id given)")
    p.add_argument("--teams", type=int, default=12)
    p.add_argument("--league-id", help="Sleeper league id to import settings from")
    p.add_argument("--season", type=int, help="draft/target season (default: current)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fantasy_bot",
                                     description="Fantasy football draft assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("rankings", help="static VORP rankings")
    _add_league_args(pr)
    pr.add_argument("--top", type=int, default=50)
    pr.add_argument("--position", help="filter to a position (QB/RB/WR/TE)")
    pr.set_defaults(func=cmd_rankings)

    pb = sub.add_parser("backtest", help="walk-forward backtest vs baseline")
    _add_league_args(pb)
    pb.add_argument("--history", type=int, default=8,
                    help="seasons of history to pull")
    pb.set_defaults(func=cmd_backtest)

    pd_ = sub.add_parser("draft", help="live Sleeper draft recommendations")
    _add_league_args(pd_)
    pd_.add_argument("--draft-id", required=True, help="Sleeper draft id")
    pd_.add_argument("--slot", type=int, help="your draft slot (1..N)")
    pd_.add_argument("--user-id", help="your Sleeper user id (tracks your roster)")
    pd_.add_argument("--username", help="your Sleeper username (resolved to user id)")
    pd_.add_argument("--top", type=int, default=12)
    pd_.add_argument("--watch", action="store_true", help="poll for live updates")
    pd_.add_argument("--interval", type=float, default=5.0)
    pd_.set_defaults(func=cmd_draft)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
