# Fantasy Football Draft Assistant

A live, **draft-state-aware** recommendation engine. It does not produce a static
"best players by position" list — at each of your picks it recommends the best
available player given who's already gone, your current roster and remaining
needs, your league's scoring/roster settings, and each remaining player's
projected value *and uncertainty*.

Built to the architecture in [`fantasy_draft_assistant_plan.md`](fantasy_draft_assistant_plan.md).

## Layers

| Layer | Module | What it does |
|------|--------|--------------|
| 1 · Ingestion | `data/nfl.py`, `data/sleeper.py`, `data/cache.py` | Pull nflverse stats/injuries/snaps (via `nflreadpy`) + live Sleeper draft state. All pulls cached to `data_cache/` with timestamps. |
| 2 · Features | `features.py` | Per-game rates (not season totals), opportunity metrics (target share, air-yards share, WOPR, snap %), age, experience, prior-year lag. |
| 3 · Projection | `projection.py`, `backtest.py` | Per-position gradient-boosted regression of next-season PPG **with a p10–p90 uncertainty band**. Validated by a walk-forward backtest vs a naive baseline. |
| 4 · Valuation | `valuation.py` | VBD/VORP using the league's actual roster requirements. Replacement level recomputed **dynamically** as the draft depletes a position. |
| 5 · Injury | `injury.py` | Rule-based classifier turning official injury reports into Out/Doubtful/Questionable/Probable/Healthy + an availability multiplier. |
| 6 · Decision | `draft.py` | `score = dynamic VORP × positional need × availability`, plus Sleeper live-draft sync. |
| 7 · Interface | `cli.py` | `rankings`, `backtest`, `draft` commands (rich terminal tables). |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> Note: the plan named `nfl_data_py`, but that package hard-pins `pandas<2` /
> `numpy<2` and no longer builds on modern Python. We use **`nflreadpy`**, its
> actively-maintained successor, which reads the identical nflverse data.

## Usage

Rankings (static pre-draft VORP) for your league settings:

```bash
python -m fantasy_bot.cli rankings --scoring ppr --teams 12 --top 50
python -m fantasy_bot.cli rankings --scoring half --position RB
python -m fantasy_bot.cli rankings --league-id <SLEEPER_LEAGUE_ID>   # import real settings
```

Validate the model (walk-forward, no lookahead) before trusting it:

```bash
python -m fantasy_bot.cli backtest --scoring ppr
```

Live draft assistant (dynamic, need-aware recommendations):

```bash
# one-shot snapshot
python -m fantasy_bot.cli draft --draft-id <SLEEPER_DRAFT_ID> --slot 5
# live polling (auto-updates as picks happen)
python -m fantasy_bot.cli draft --draft-id <SLEEPER_DRAFT_ID> --slot 5 --watch
# import league settings + infer your slot from your user id
python -m fantasy_bot.cli draft --draft-id <ID> --league-id <ID> --user-id <ID> --watch
```

Scoring presets: `ppr`, `half`, `standard`, `te_premium`. Any `--league-id`
overrides presets with the league's real scoring + roster settings.

## Command reference

Run `python -m fantasy_bot.cli -h` or `python -m fantasy_bot.cli <command> -h`
for built-in help at any time.

### Shared league flags (all commands)

| Flag | Default | Description |
|------|---------|-------------|
| `--scoring` | `ppr` | Scoring preset: `ppr`, `half`, `standard`, `te_premium` |
| `--teams` | `12` | Number of teams in the league |
| `--league-id` | — | Sleeper league id; **overrides** `--scoring`/`--teams` with the league's real scoring + roster settings |
| `--season` | current NFL season (from Sleeper) | Target/draft season to project |

### `rankings` — static pre-draft VORP board

| Flag | Default | Description |
|------|---------|-------------|
| `--top` | `50` | How many players to show |
| `--position` | — | Filter to one position (`QB`/`RB`/`WR`/`TE`) |

```bash
python -m fantasy_bot.cli rankings --scoring half --teams 10 --top 40
python -m fantasy_bot.cli rankings --position RB
python -m fantasy_bot.cli rankings --league-id <SLEEPER_LEAGUE_ID>
```

### `backtest` — walk-forward validation vs baseline

| Flag | Default | Description |
|------|---------|-------------|
| `--history` | `8` | Number of past seasons of data to pull for the backtest |

```bash
python -m fantasy_bot.cli backtest --scoring ppr
python -m fantasy_bot.cli backtest --scoring te_premium --history 6
```

### `draft` — live Sleeper draft assistant

| Flag | Default | Description |
|------|---------|-------------|
| `--draft-id` | **required** | Sleeper draft id to sync |
| `--slot` | — | Your draft slot (`1..N`); enables the personalized positional-need boost |
| `--user-id` | — | Your Sleeper user id; tracks your roster / infers your slot |
| `--username` | — | Your Sleeper username (resolved to a user id) |
| `--top` | `12` | How many recommendations to show |
| `--watch` | off | Poll for live updates and re-render as picks happen |
| `--interval` | `5.0` | Seconds between polls (only with `--watch`) |

```bash
# one-shot snapshot
python -m fantasy_bot.cli draft --draft-id <SLEEPER_DRAFT_ID> --slot 5

# live, auto-updating, importing real league settings + inferring your slot
python -m fantasy_bot.cli draft --draft-id <SLEEPER_DRAFT_ID> --league-id <ID> \
    --user-id <ID> --watch --interval 3 --top 15
```

**Identify yourself so it can track your roster.** Pass `--slot`, `--user-id`,
or `--username`. Without one of these the assistant cannot tell which picks are
yours, so need-based advice is **off** and you get raw best-available — which
mid-draft tends to keep surfacing the same position (e.g. QBs). The tool prints
a warning banner in this case.

## Design notes / honest limitations

- **Model beats the naive baseline** ("last year's PPG") overall and in every
  recent season, most clearly at WR/RB/TE; QB is roughly a wash (last-year QB
  scoring is a very strong anchor). Run `backtest` to see current numbers.
- **Rookies / players with no prior NFL season are not projected** — the model
  is history-based. They'll be missing from the board (a known MVP gap; the
  plan defers rookie modeling / ADP-only fallback).
- Kicker/DST projections are intentionally shallow (skill positions are the
  focus). VORP still slots them via roster math.
- Sentiment/social signal is deliberately **out of scope** for v1 per the plan.
