# Fantasy Football Draft Assistant — Build Plan

## 0. Problem Statement (read this before building anything)

The deliverable is NOT a static list of "best players by position." It is a **live, draft-state-aware recommendation engine** that, at each of your picks, tells you the best available player given:
- who has already been drafted (by anyone, any team)
- your current roster composition and remaining needs
- league scoring settings and roster requirements
- projected value AND uncertainty for each remaining player

If the system can't answer "given picks 1-14 are gone and I have 1 QB/2 RB/1 WR, who's my best pick at 1.15," it hasn't solved the actual problem.

## 1. Scope and Non-Goals

**In scope (MVP):**
- Pre-draft player valuation (VBD/VORP) by position, given league settings
- Live draft tracking (sync to Sleeper draft ID) with pick-by-pick recommendations
- Injury/availability status ingestion (structured signal, highest priority NLP work)
- Point projections with an uncertainty band, not just a single number

**Explicitly out of scope for v1 (revisit later):**
- Reddit/social sentiment analysis — noisy, easy to overfit, low marginal value vs. ADP
- In-season waiver wire / trade recommendations — separate project
- Auction draft support — snake draft only for v1

## 2. Architecture (layers)

### Layer 1 — Data Ingestion
- `nfl_data_py`: historical player stats, snap counts, target share, red zone usage
- Sleeper API: live ADP, draft state (picks made, draft order), league scoring settings
- FantasyPros (or similar): expert consensus rankings as a prior/sanity check against your own model
- Injury feed (official NFL injury reports via nfl_data_py or a scraped source): status, practice participation trend
- Persist raw pulls — don't re-fetch and re-derive every run; cache with timestamps

### Layer 2 — Feature Engineering
- Per-game rate stats (not just season totals — avoid rewarding players who accumulated garbage-time stats)
- Opportunity metrics: target share, air yards share, red zone touches, snap %
- Strength of schedule (remaining, if doing in-season; historical, if pre-draft)
- Injury history / games-missed base rate
- Age/experience curve by position (RBs decline earlier than WRs/QBs — this is a real, well-documented effect, make sure the agent doesn't ignore it)

### Layer 3 — Projection Model
- Start simple: regression (ridge/gradient boosted trees) predicting fantasy points/game
- Output a **distribution or at minimum a confidence interval**, not a point estimate
- Validate with a walk-forward backtest (train on years N, N-1, N-2 → predict year N+1). Do NOT randomly split rows across seasons — that leaks future info into training
- Compare against a dumb baseline (last year's per-game average) — if your model doesn't beat that, it's not adding value

### Layer 4 — Valuation (VBD/VORP)
- Convert point projections into value over replacement, using league's actual roster requirements (e.g., replacement level RB = RB currently going as RB30 in a 12-team, 2-RB-starter league)
- This is the layer that makes cross-position comparison possible ("is this WR better than that RB right now") — a raw point projection can't do this alone
- Re-rank dynamically as the draft progresses: replacement level shifts as players are taken

### Layer 5 — NLP / Unstructured Signal
- Priority 1: injury status classifier (out/doubtful/questionable/probable) from injury reports — high signal, low ambiguity
- Priority 2 (optional, lower ROI): beat-writer depth chart signals ("X is trending toward more snaps") — treat as a small adjustment, not a primary input
- Explicitly deprioritize general sentiment/hype scoring from Reddit or Twitter unless you've validated it adds predictive power over ADP alone — test this, don't assume it

### Layer 6 — Draft Assistant / Decision Layer
- Input: current draft board state, your roster, league settings
- Output: ranked list of best-available players adjusted for your positional need (not just raw value — a top overall RB is less valuable to you if you already have 3 RBs and need a WR)
- Sync to Sleeper's live draft via their API/websocket to auto-update state instead of manual entry

### Layer 7 — Interface
- v1: CLI or simple local web page, single source of truth = current draft state
- Show: recommended pick, next-best alternatives, why (projection + scarcity + need), and a manual override

## 3. Build Order (so the agent doesn't over-invest early)

1. Data ingestion + static VBD rankings (no NLP, no live draft) — validate this against known good rankings sources first
2. Backtest the projection model against a naive baseline — don't proceed until it beats the baseline
3. Add live Sleeper draft sync + dynamic re-ranking by need
4. Add injury status NLP layer
5. (Optional, only if 1-4 are solid) sentiment/news layer, A/B tested for actual predictive lift

## 4. Validation Checklist Before Trusting Output
- [ ] Backtested walk-forward, no lookahead bias
- [ ] Model beats "last year's per-game average" baseline
- [ ] Projections include uncertainty, not just point estimates
- [ ] Rankings respect actual league scoring settings (PPR vs standard vs half, TE premium, etc.)
- [ ] Recommendations update correctly when a run of players at one position depletes it
- [ ] Injury status pulled from official reports, not inferred from stale stats
