# IPL Result Predictor — Revamp Design

Date: 2026-12-03
Branch: `revamp-fastapi`

## Intent

This is a college project. It must hold up to questioning from examiners: every number shown must be real, every feature must be explainable in a sentence, and the evaluation must not leak future information. The current app (Django, 71 training rows, leaked end-of-season features, misaligned feature columns, hardcoded metrics) fails all three. We replace it wholesale.

## Goals

- Predict the winner of an IPL match, after the toss, from: the two teams, venue, toss winner, toss decision, and both playing XIs.
- Use the full IPL history available from Cricsheet (2008 through the latest season in the archive, expected 2026).
- Compute every feature for a match only from matches played strictly before it.
- Get the best honest accuracy the data allows, and show it beats simple baselines on seasons the model never saw.
- Serve it with FastAPI: a JSON API plus plain HTML/JS pages served by the same process.
- Code is commented with the *why*, and a README explains the method, so the student can defend it.

## Non-goals

- No non-IPL data (T20Is, other leagues) for player ratings. Debutants fall back to a prior. Can be a future extension.
- No live/in-match prediction (ball-by-ball win probability).
- No user accounts, database server, or deployment setup. Runs locally.
- No React or JS build step.

## Anti-goals (failure even if it "works")

- Any feature computed with information from the match itself or later matches.
- Any metric on screen that is not read from the evaluation output file.
- A random train/test split.
- Training features and inference features computed by different code paths.

## Constraints

- Model: scikit-learn `RandomForestClassifier` only (user decision).
- Target: binary, "team1 wins" (user decision). UI still shows the predicted winner's name and probability.
- Frontend: FastAPI JSON API + static HTML/CSS/vanilla JS served by FastAPI (user decision).
- Playing XI: auto-filled with each team's most recent XI, editable by the user (user decision).
- Python venv inside the project folder; dependencies pinned in `requirements.txt`.
- Data source: Cricsheet `https://cricsheet.org/downloads/ipl_json.zip` (5.2 MB, updated 2026-11-03). Raw files are gitignored; a script downloads them.

## Approaches considered

Frontend:
1. **FastAPI JSON API + static HTML/JS served by FastAPI — chosen.** One process, no build step, clean API/UI split, `/docs` Swagger page is demoable.
2. FastAPI + React SPA. More modern look, but adds a Node toolchain and non-ML code to defend.
3. FastAPI + Jinja2 server-rendered pages. Simplest, but the editable XI picker needs client-side JS anyway, so a JSON API is cleaner.

Target:
1. **Binary "team1 wins" — chosen.** Two outcomes per match, no dead classes for defunct teams, all matches train one decision rule.
2. Multiclass winner name (original). Wastes probability on teams not playing; defunct franchises become dead classes; rejected.

Accuracy levers (all chosen, ordered by expected value):
1. Playing-XI strength from pre-match player career stats.
2. Elo team ratings updated after every match.
3. Forest hyperparameter tuning with time-ordered cross-validation.

## Design

### Layout

```
IPL-Result-Predictor/
  requirements.txt  README.md  .gitignore
  data/raw/            # downloaded zip + extracted JSON (gitignored)
  data/processed/      # CSVs built by ingest (gitignored, rebuildable)
  artifacts/           # model.joblib, metadata.json, metrics.json (committed: small, needed to run the app)
  ipl/
    download.py        # fetch + extract Cricsheet zip
    names.py           # team and venue name normalisation
    ingest.py          # JSON -> matches.csv, player_innings.csv
    features.py        # chronological feature engine (shared by train and serve)
    train.py           # split, tune, baselines, metrics, save artifacts
    predict.py         # load artifacts, build features for a hypothetical match
  app/
    main.py            # FastAPI routes + static mount
  web/
    index.html  app.js  style.css
  tests/
```

The old Django code, `data2.db`, and the old pickles are deleted from the branch (they stay in git history).

### Data ingest

- Parse every match JSON: date, season, venue, city, teams, toss winner/decision, outcome (winner, super-over winner, no result), method (D/L), both XIs (`info.players`), and Cricsheet player registry IDs (`info.registry`).
- Use Cricsheet registry IDs as player keys (names are ambiguous).
- Impact Player rule (2023 onward): a team may field 12 players. Ingest keeps everyone who took part (11 or 12) and flags the impact substitute if Cricsheet marks one (verify the exact JSON field after download; if it is not marked, keep all listed players unflagged). *Builder's call.*
- From deliveries, build one row per player per match: runs, balls faced, dismissed, balls bowled, runs conceded, wickets. Wides/no-balls handled per Cricsheet conventions (wides do not count as balls faced; bowler-credited wickets exclude run outs).
- Team names normalised to current franchise codes where the franchise is continuous (Delhi Daredevils → DC, Kings XI Punjab → PBKS, Royal Challengers Bangalore/Bengaluru → RCB). Deccan Chargers stays separate from SRH (different franchise). Defunct teams (GL, RPS, KTK, PW) are kept for history and feature computation but not offered in the UI.
- Venue names normalised (e.g. "M.Chinnaswamy Stadium" and "M Chinnaswamy Stadium, Bengaluru" → one name).
- Matches with no result are excluded from training but still processed in order (they do not update ratings). Tied matches use the super-over winner.

### Feature engine

One function walks matches in date order, keeping running state. For each match it first **emits features from the current state**, then **updates the state with the result**. This ordering is the leakage guarantee, and a test asserts it.

Features, each as a team1-minus-team2 difference where that makes sense:

| Feature | Definition |
|---|---|
| `elo_diff` | Elo rating difference before the match (K and season-start regression toward mean tuned on training data only). |
| `form_diff` | Win rate over each team's last 5 matches (all seasons). |
| `season_winpct_diff` | Win rate so far this season (0.5 prior with shrinkage early in the season). |
| `h2h_team1_winpct` | Team1's win rate vs team2 over prior meetings, shrunk toward 0.5. |
| `venue_winpct_diff` | Each team's prior win rate at this venue, shrunk toward 0.5. |
| `is_home_team1`, `is_home_team2` | Venue is in the team's home city (static mapping). |
| `toss_won_team1` | 1 if team1 won the toss. |
| `toss_bat` | 1 if the toss winner chose to bat. |
| `venue_chase_winpct` | Prior share of matches at this venue won by the chasing side, shrunk toward the league average. |
| `xi_bat_diff` | Sum of the **top 7** pre-match batting ratings among the players who took part. |
| `xi_bowl_diff` | Sum of the **top 5** pre-match bowling ratings among the players who took part. |
| `xi_exp_diff` | Median prior IPL matches played by the players who took part. |

Fixed top-7 / top-5 counts (a T20 side bats about 7 and bowls 5) keep these features on the same scale whether a team used 11 players (pre-2023) or 12 (Impact Player era). *Builder's call.*

Player ratings (pre-match, IPL career, empirical-Bayes shrinkage so a player with 3 innings does not look elite):
- Batting rating: shrunk runs-per-ball × shrunk runs-per-innings, combined into expected runs contributed.
- Bowling rating: shrunk wickets-per-ball and economy, combined into expected runs saved vs league average.
- Players with no history get the prior (league average for their role, or zero contribution).

Exact rating formulas are the builder's call, as long as they use only prior matches and are explained in comments and the README.

**Orientation:** Cricsheet's team1/team2 order is not random. In training, each match is added in both orientations (features negated/swapped, label flipped) so the model cannot learn an ordering bias. Cross-validation folds group both copies of a match together. At inference, predict both orientations and average.

### Training and evaluation

- Train: seasons up to and including 2024. Test: 2025 and 2026 (whatever the archive holds after 2024). The test set is untouched until the final run.
- Tuning: `TimeSeriesSplit`-style folds by season within the training set (train on seasons < s, validate on s). Grid over `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`. `random_state` fixed.
- Baselines on the same test set: coin flip (0.5), toss winner wins, higher Elo wins, better last-5 form wins, home team wins (where one exists).
- Metrics: accuracy with a 95% bootstrap confidence interval, log-loss, Brier score, ROC AUC, and a calibration table (predicted probability bins vs actual win rate). Permutation feature importance on the test set.
- All of this is written to `artifacts/metrics.json`. The UI reads only this file.
- Honest expectation: about 58–65% test accuracy. No accuracy target is promised; the claim is "beats baselines on unseen seasons".
- Final model is refit on all data (train + test) for serving, after the test numbers are recorded. Metrics shown remain the held-out numbers, and the README says so.

### Inference

- At startup the app loads the model and replays the feature engine over all matches to get the latest state (Elo, form, player ratings, venue stats). This is the same code path as training.
- So a fresh clone runs without network access, `data/processed/` (the ingested CSVs, a few MB) is committed. Only `data/raw/` is gitignored. Re-running `download.py` + `ingest.py` refreshes it. *Builder's call.*
- `predict.py` builds a feature row for a hypothetical next match from that state, using the same functions as training.
- "Season so far" for a hypothetical match means the latest season in the data.

### API

| Method | Path | Returns |
|---|---|---|
| GET | `/api/teams` | Active franchises. |
| GET | `/api/venues` | Venues used in the last few seasons. |
| GET | `/api/teams/{team}/squad` | Players who played for the team in the latest season, with the most recent XI (and impact player, if any) flagged. |
| GET | `/api/players?q=` | Search over every player with IPL history, for transfers and returning players. |
| POST | `/api/predict` | Input: team1, team2, venue, toss_winner, toss_decision, xi1 (11 player IDs), xi2 (11). Optional `impact1`, `impact2` (one player ID each). Output: predicted winner, both win probabilities, the feature values used. |
| GET | `/api/model` | Contents of `metrics.json`: test metrics, baselines, calibration, feature importance, data range. |

Validation with Pydantic: teams distinct, toss winner is one of the two teams, decision is bat/field, each XI has exactly 11 unique players, impact players (optional) are not in their own XI. A player ID is either a known player or the special value `"debutant"`, which may repeat and uses the no-history prior. Errors return 422 JSON, never a 500.

### Web UI

Single page, three areas:

```
[ Team 1 ▼ ]  vs  [ Team 2 ▼ ]     Venue [▼]   Toss [Team ▼] [Bat/Field]
┌ Team 1 XI ───────────┐  ┌ Team 2 XI ───────────┐
│ chips × 11  (remove) │  │ chips × 11           │
│ + add from squad ▼   │  │ + add from squad ▼   │
└──────────────────────┘  └──────────────────────┘
                [ Predict ]
Result: KKR 63%  ███████████░░░░░  37% MI
        feature values used (table)
Model card: test accuracy ± CI vs baselines, calibration, top features, data range
```

Picking a team auto-fills its most recent XI and impact player. "Add player" offers the team's latest squad first, then a search over all IPL players, plus an "Uncapped debutant" entry. Predict is disabled until both XIs have 11 players; the impact slot is optional. *Builder's call.*

### Testing

- Leakage test: features for match N are identical whether or not matches N..end exist in the input.
- Orientation test: swapping team1/team2 gives complementary probabilities.
- Ingest tests on a couple of small fixture JSON files (super-over tie, no result, D/L).
- API tests with FastAPI `TestClient`: happy path, invalid input returns 422.

## Left to the builder

- Exact player rating formulas and shrinkage strengths.
- Elo K-factor and season regression (tuned on training seasons only).
- Home-city mapping contents.
- UI styling.
