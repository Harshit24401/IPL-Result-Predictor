# IPL Result Predictor

Predicts the winner of an Indian Premier League match after the toss, using the two teams, the venue, the toss result and both playing XIs. A scikit-learn `RandomForestClassifier` does the predicting, a FastAPI app serves it, and a small HTML/JS page lets you set up a match.

The main claim of this project is about method, not about a headline accuracy number. Every input is computed only from matches played *before* the one being predicted, the model is tested on seasons it never saw, and its results are compared against simple rules. Under those conditions, pre-match information predicts IPL results only a little better than chance. The numbers below show exactly how much.

## Quick start

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app
```

Open http://127.0.0.1:8000. The interactive API docs are at http://127.0.0.1:8000/docs.

No download is needed: the processed data (`data/processed/`) and the trained model (`artifacts/`) are committed, so the app runs offline.

## Rebuilding everything from scratch

```bash
.venv/bin/python -m ipl.download     # fetch Cricsheet's IPL archive (about 5 MB) into data/raw/
.venv/bin/python -m ipl.ingest       # JSON -> data/processed/*.csv
.venv/bin/python -m ipl.experiment   # optional: re-run the variant comparison (reports/experiments.csv)
.venv/bin/python -m ipl.train        # train, evaluate, write artifacts/
.venv/bin/pytest                     # 60 tests
```

## Data

[Cricsheet](https://cricsheet.org) publishes ball-by-ball records of every IPL match under the Open Data Commons Attribution licence. The archive used here holds **1,243 matches from 18 April 2008 to 31 May 2026**. Each match file contains both playing XIs with stable player IDs. That is what lets the model rate the players actually on the field instead of just the team name.

Ingest (`ipl/ingest.py`) produces three tables:

| File | One row per | Contents |
|---|---|---|
| `matches.csv` | match | date, season, venue, teams, toss, winner, result type, both XIs, Impact Players, innings totals, win margin |
| `player_innings.csv` | player per match | runs, balls faced, dismissed, balls bowled, runs conceded, wickets |
| `players.csv` | player | Cricsheet ID and name |

Cleaning decisions:
- **Franchise renames are merged.** Delhi Daredevils became DC, Kings XI Punjab became PBKS, and both spellings of RCB merge. Deccan Chargers stays separate from Sunrisers Hyderabad because it is a different franchise.
- **Renamed grounds are merged.** For example, Feroz Shah Kotla is now Arun Jaitley Stadium.
- **The season comes from the match date.** Cricsheet labels some seasons "2007/08" or "2020/21", which would otherwise mislabel whole seasons.
- **Tied matches count for the super-over winner.** No-result matches (9) are not used as training examples, but their deliveries still count towards player statistics.
- **Impact Players are included.** Since 2023 a team can field 12 players. The substitute is included in the side and flagged.

## Method

### The leakage rule

The feature engine (`ipl/features.py`) walks through matches in date order. For each match it first computes the features from what it has seen so far, and only then learns that match's result. So no feature can contain information from the match itself or from later matches. `tests/test_features.py::test_no_leakage` checks this directly. It builds features for the first 400 matches alone, and again with all 1,243 matches present, and asserts the two are identical.

The old version of this project failed this rule. Its "recent wins" and "season record" columns were end-of-season totals, so a feature for the season opener already contained the results of the final.

### Features

Most features are "team 1 minus team 2" differences, so swapping the teams just flips their sign.

| Feature | What it measures | Why it might matter |
|---|---|---|
| `elo_diff` | Elo rating gap. Ratings update after every match; a bigger win margin moves them more; each new season pulls every team halfway back to average | Long-run team strength, adjusted for squad turnover between auctions |
| `form_diff` | Win rate over each team's last 5 matches | Short-term momentum |
| `season_winpct_diff` | Win rate so far this season | How this year's squad is doing |
| `h2h_team1_winpct` | Team 1's record against this opponent | Matchup effects |
| `venue_winpct_diff` | Each team's record at this ground | Ground familiarity |
| `is_home_team1`, `is_home_team2` | Playing at its home ground | Home advantage |
| `toss_won_team1`, `toss_bat` | Who won the toss and whether they batted | Batting order is known after the toss |
| `venue_chase_winpct` | How often the chasing side wins at this ground | Dew and pitch effects |
| `xi_bat_diff` | Sum of the top 7 batting ratings in each XI | Batting strength of the actual players |
| `xi_bowl_diff` | Sum of the top 5 bowling ratings in each XI | Bowling strength of the actual players |
| `xi_exp_diff` | Median prior IPL matches per player | Experience |
| `nrr_diff` | Net run rate over the last 10 matches | *How much* a team wins or loses by, not just whether |

Every rate is **shrunk** toward a sensible prior: `(successes + k * prior) / (trials + k)`. Two teams meeting for the first time get a head-to-head of exactly 0.5 rather than a division by zero, and one lucky match cannot make a team look dominant.

### Player ratings (`ipl/ratings.py`)

Raw averages fail on small samples. A batter with one 18-off-3-balls cameo has a strike rate of 600. So each player's rates are shrunk toward the league average, as if every player started with some "phantom" average balls (60 for batting, 120 for bowling). A player with 3 real balls stays almost exactly league-average; one with 2,000 balls is rated almost entirely on their own record. This is the posterior mean under a prior centred on the league rate (empirical Bayes).

- **Batting rating:** expected runs per appearance = shrunk runs per ball × shrunk balls faced per appearance.
- **Bowling rating:** expected runs saved in a full 4-over spell compared with an average bowler. A wicket is valued at 20 runs.
- **Uncapped debutant:** a player with no IPL record gets 80% of an average batter's rating and a neutral bowling rating.

The side's batting strength sums the **top 7** ratings and its bowling strength the **top 5**. Fixed counts keep 11-player sides (before 2023) and 12-player sides (Impact Player era) comparable.

### Training and evaluation (`ipl/train.py`, `ipl/experiment.py`)

- **Target:** binary, "did team 1 win?". The page still shows the predicted winner's name.
- **Orientation augmentation:** every training match appears twice, once from each side, with the label flipped. Without this, the model could learn a quirk of how Cricsheet orders teams: team 1 bats first in 76% of matches (`team1_bats_first_share` in `metrics.json`). At prediction time both orientations are scored and averaged, so the answer cannot depend on which team you pick as "Team 1".
- **Time split:** training uses 2009–2024, testing uses **2025 and 2026 (144 matches)**. 2008 rows are dropped from training because, with no history, every feature is just its starting value. No random split is used anywhere.
- **Choosing the model:** 72 variants were compared in `ipl/experiment.py`: six feature sets, recency weighting with a half-life of 2 seasons, 4 seasons, or none, margin-aware Elo on or off, and tree depth 3 or 5. Each variant was trained on seasons before *s* and scored on *s*, for the dev seasons 2023 and 2024 (the Impact Player era inside the training years). Variants were ranked by pooled log-loss, and all 72 results are in `reports/experiments.csv`. No variant was scored on 2025–26. **Disclosure:** before this round, one first configuration was run on 2025–26 (output in `reports/first_run_log.txt`). Its per-feature results were inspected, and that diagnosis — some player features pointing the opposite way in the Impact Player era — is why the round focused on 2023–24 and recency weighting. So the test seasons are not perfectly untouched: they shaped *what was tried*, though never *which variant won*.
- **Chosen configuration:** the 14 features above; recent seasons weighted more (weight halves every 2 seasons back); Elo with K = 16, 50% pull-back each new season, margin-aware; 400 trees, maximum depth 3, at least 20 matches per leaf, √(features) tried per split.
- **Serving model:** after the test numbers were recorded, the same configuration was refit on all seasons (2009–2026). The metrics shown are still the held-out test numbers.
- **Which season a prediction is for:** during a season, predictions use that season's record so far. Once the last season in the data is over (no match for 30 days), a prediction is treated as the opener of the *next* season: season records start at zero and Elo is pulled back toward average, exactly as every season opener looked in training.

## Results

Held-out test on 2025–2026 (144 matches the model never saw while being built):

| Metric | Model | Reference |
|---|---|---|
| Accuracy | **49.3%** | 95% bootstrap interval 41.0%–57.6% |
| Log-loss | **0.690** | 0.693 = always saying 50/50 |
| Brier score | **0.249** | 0.250 = always saying 50/50 |
| ROC AUC | **0.52** | 0.50 = random |

Simple rules on the same 144 matches:

| Rule | Accuracy |
|---|---|
| Better recent form wins | 56.9% |
| Toss winner wins | 55.6% |
| Higher Elo wins | 53.5% |
| Coin flip | 50.0% |
| Home team wins (131 matches with exactly one home side) | 45.8% |

On the dev seasons 2023–24 (144 matches), the same rules scored very differently: toss winner 45.1%, better form 48.6%, higher Elo 47.9%. The chasing side's win rate also swings between 43% and 68% from season to season. Both sets of figures are recorded in `artifacts/metrics.json` (`dev_baselines`, `chase_win_rate_by_season`). With about 145 matches, a few points either way is luck, and no rule or model here is reliably better than a coin flip.

### How to read this

- The model's probabilities are very slightly better than saying 50/50 every time (log-loss 0.690 vs 0.693). Its win/loss calls are not reliably better than chance. The 95% interval for accuracy includes 50%.
- The rules that happen to beat 50% on the test seasons fell *below* 50% on the dev seasons. Picking one of them after seeing the test numbers would be fitting to noise.
- The first version of this model, trained on the 13 original features with a standard grid search, scored 47.9% (AUC 0.46) on the same test seasons (`reports/first_run_log.txt`). As disclosed above, looking at that run influenced what the improvement round tried; the round itself scored variants only on the dev seasons.
- The previous version of this project reported 75% accuracy. That came from end-of-season statistics leaking into the features, plus metrics that were hard-coded rather than measured.

### Limitations

- Player history is IPL-only. A player's T20 record in internationals or other leagues is ignored, so overseas debutants are underrated.
- The test set is small (144 matches), so every accuracy figure carries roughly ±8 points of uncertainty.
- Rules changed during the data period (Impact Player from 2023, rising scores), so older seasons describe today's game less well. Recency weighting helps only a little.
- The home-ground mapping is static. It does not know which seasons were played at neutral venues (2020–21 in the UAE, for example).
- Things the model cannot see: pitch reports, weather and dew forecasts, injuries announced at the toss, and in-match events.

## Project layout

```
ipl/download.py     fetch and extract the Cricsheet archive
ipl/names.py        team and venue name normalisation, home grounds
ipl/ingest.py       Cricsheet JSON -> processed CSVs
ipl/ratings.py      shrunk player batting/bowling ratings, career and recent form
ipl/features.py     chronological feature engine (shared by training and serving)
ipl/experiment.py   variant comparison on the 2023-24 dev seasons
ipl/train.py        final training, held-out evaluation, baselines, artifacts
ipl/predict.py      serving logic: replay history, predict a hypothetical match
app/main.py         FastAPI routes and input validation
web/                the page (HTML, CSS, vanilla JS)
artifacts/          model.joblib, metadata.json, metrics.json
reports/            experiments.csv, first_run_log.txt
tests/              pytest suite (60 tests)
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/teams` | Current franchises |
| GET | `/api/venues` | Grounds used since 2022 |
| GET | `/api/teams/{team}/squad` | Players used this season; most recent XI and Impact Player flagged |
| GET | `/api/players?q=` | Search every player with IPL history |
| POST | `/api/predict` | Predict a match (body: teams, venue, toss, `xi1`, `xi2`, optional `impact1`/`impact2`) |
| GET | `/api/model` | Contents of `artifacts/metrics.json` |

Invalid input (same team twice, toss winner not playing, an XI without exactly 11 players, a player in both XIs, an unknown player or venue) returns HTTP 422 with a message. `"debutant"` can stand in for any uncapped player.

## Likely viva questions

**Why is the accuracy so low?** T20 cricket is close to random given pre-match information: one over can swing a match, and in this data even simple rules like "the toss winner wins" land anywhere between 45% and 56% depending on the seasons tested. With 144 test matches, we cannot distinguish this model from 50%, and the README says so rather than reporting a leaked number.

**How do you know there is no leakage?** The engine computes features before updating its state with each result, and a test proves that features for early matches are unchanged when later matches are added. The split is by time, and no variant was ever scored on the test seasons (with the one first-run look disclosed above).

**Why not a random train/test split?** It would let the model learn from a May 2025 match and be tested on an April 2025 match. That is using the future.

**Why binary instead of predicting the winner's name?** Only two teams can win any match. A 10-class model wastes probability on teams that are not playing and creates dead classes for defunct franchises.

**Why duplicate every match with the teams swapped?** So the model learns cricket, not the order in which the data source lists the teams. Team 1 bats first in 76% of Cricsheet matches.

**What is shrinkage and why use it?** Pulling small-sample rates toward a prior. It stops a player with one great innings, or a team that has met an opponent once, from looking extreme.

**Why log-loss to choose the model?** It scores the probabilities, not just right or wrong. On small samples it is more stable than accuracy, and it punishes overconfidence.

**Why does the baseline beat the model on the test seasons?** On 144 matches, 57% vs 49% is within luck. The same baseline scored 48.6% on 2023–24. Choosing it after seeing the test set would be overfitting to that test set.

**What would improve it?** Player ratings from all T20 cricket (not just IPL), pitch and weather data, and more seasons in the Impact Player era for both training and testing.
