# IPL Result Predictor Revamp — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Django app with a leakage-free IPL winner predictor (RandomForest, binary target) trained on full Cricsheet history and served by FastAPI with a static HTML/JS UI.

**Architecture:** `ipl/` is a pure-Python pipeline: download → ingest (JSON → CSVs) → chronological feature engine → train/evaluate → artifacts. `app/` is a thin FastAPI layer over `ipl.predict.Predictor`, which replays the same feature engine at startup. `web/` is static files calling the JSON API.

**Tech Stack:** Python 3.11+, pandas, numpy, scikit-learn, joblib, FastAPI, uvicorn, pydantic v2, pytest, httpx.

**Spec:** `docs/superpowers/specs/2026-12-03-ipl-revamp-design.md`

## Global Constraints

- Model is `sklearn.ensemble.RandomForestClassifier` only, `random_state=42`.
- Target is binary `team1_won` (1/0). UI shows winner name + both probabilities.
- Every feature for match N uses only matches with an earlier position in date order. Emit features, *then* update state.
- Train seasons ≤ 2024; test seasons = every season > 2024 in the data. Test set used once, after tuning.
- No random train/test split anywhere. CV folds are whole seasons.
- Training and serving build features through the same `FeatureEngine` code.
- Every metric shown in the UI is read from `artifacts/metrics.json`.
- Player key = Cricsheet registry ID. Special ID `"debutant"` = no-history prior.
- `data/raw/` gitignored; `data/processed/` and `artifacts/` committed.
- venv at `.venv/` in project root; versions pinned in `requirements.txt`.
- Invalid API input returns 422 JSON, never 500.
- Code comments explain *why*; README explains the method for a viva.

## Review Focus

1. **Venue spelling drift** — the same ground appears under 2–3 names across seasons; venue features silently reset if normalisation misses one. Test: every 2023+ venue maps to a name in `VENUE_ALIASES` values or itself, and `/api/venues` has no near-duplicates (Task 2, Task 3 data check).
2. **Team with no prior matches at a venue / vs an opponent** — shrinkage must give 0.5, not divide by zero. Test in Task 5.
3. **Same player picked in both XIs, or impact player inside own XI** — must be 422. Test in Task 8.
4. **First match of a new franchise (e.g. GT/LSG 2022)** — Elo starts at 1500, form/season features at prior; no NaN reaches the model. Test in Task 5 (`test_no_nan_features`).
5. **Season label "2020/21"** — season must come from the match date year, so 2020 and 2021 do not merge. Test in Task 3.

---

### Task 1: Scaffold, clean out Django, download data

**Files:**
- Delete: `manage.py`, `cricket_predictor/`, `predictor/`, `data2.db`, `cricket_prediction_model.pkl`, `label_encoders.pkl`
- Create: `requirements.txt`, `.gitignore`, `pytest.ini`, `ipl/__init__.py`, `ipl/download.py`, `tests/__init__.py`, `tests/test_download.py`

**Interfaces:**
- Produces: `ipl.download.RAW_DIR: Path` (= `data/raw/ipl_json`), `ipl.download.download(url: str = CRICSHEET_URL, dest: Path = RAW_DIR) -> int` (returns number of match JSON files extracted). `CRICSHEET_URL = "https://cricsheet.org/downloads/ipl_json.zip"`.

- [ ] **Step 1:** Create `.venv` (`python3 -m venv .venv`), write `requirements.txt` with pinned current versions of the tech stack, `pip install -r requirements.txt`.
- [ ] **Step 2:** `.gitignore`: `.venv/`, `__pycache__/`, `data/raw/`, `.pytest_cache/`. `pytest.ini`: `testpaths = tests`.
- [ ] **Step 3: Write failing test** `tests/test_download.py::test_extract_counts_json` — build a zip in `tmp_path` containing `1.json`, `2.json`, `README.txt`; call `download(url=zip_path.as_uri(), dest=tmp_path/"out")`; assert returns `2` and both JSON files exist.
- [ ] **Step 4:** Run `pytest tests/test_download.py -v` → FAIL (module missing).
- [ ] **Step 5:** Implement `download` with `urllib.request.urlopen` (works for `file://` too) + `zipfile`, extracting only `*.json`.
- [ ] **Step 6:** Run test → PASS. Run `python -m ipl.download` → prints count (expect ~1,200).
- [ ] **Step 7:** Inspect one 2024 match JSON; record in a comment in `ipl/download.py` where Cricsheet marks impact-player substitutions (expected: `innings[].overs[].deliveries[].replacements.match[]` with `reason == "impact_player"`). Task 3 depends on this.
- [ ] **Step 8:** Delete Django files, commit: `chore: replace Django scaffold with ipl package and data download`.

### Task 2: Name normalisation

**Files:**
- Create: `ipl/names.py`, `tests/test_names.py`

**Interfaces:**
- Produces: `normalise_team(name: str) -> str` (franchise code), `normalise_venue(name: str) -> str`, `ACTIVE_TEAMS: list[str]` (`["CSK","DC","GT","KKR","LSG","MI","PBKS","RCB","RR","SRH"]`), `HOME_VENUES: dict[str, set[str]]` (team code → normalised venue names), `TEAM_NAMES: dict[str, str]` (code → display name).

- [ ] **Step 1: Write failing tests:**
```python
def test_franchise_renames():
    assert normalise_team("Delhi Daredevils") == "DC"
    assert normalise_team("Kings XI Punjab") == "PBKS"
    assert normalise_team("Royal Challengers Bangalore") == "RCB"
    assert normalise_team("Royal Challengers Bengaluru") == "RCB"
    assert normalise_team("Rising Pune Supergiants") == "RPS"
    assert normalise_team("Rising Pune Supergiant") == "RPS"
    assert normalise_team("Deccan Chargers") == "DCG"   # not SRH
def test_unknown_team_raises():
    with pytest.raises(KeyError): normalise_team("Narnia XI")
def test_venue_aliases():
    assert normalise_venue("M.Chinnaswamy Stadium") == normalise_venue("M Chinnaswamy Stadium, Bengaluru")
    assert normalise_venue("Sardar Patel Stadium, Motera") == "Narendra Modi Stadium, Ahmedabad"
def test_unknown_venue_passes_through():
    assert normalise_venue("Some New Ground") == "Some New Ground"
def test_every_active_team_has_home():
    assert set(HOME_VENUES) >= set(ACTIVE_TEAMS)
```
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement as dicts. Build `VENUE_ALIASES` by listing all distinct venue strings in the raw data (`python -c` one-off) and mapping variants to one canonical "Ground, City" name.
- [ ] **Step 4:** Run → PASS. Commit `feat: team and venue name normalisation`.

### Task 3: Ingest Cricsheet JSON

**Files:**
- Create: `ipl/ingest.py`, `tests/fixtures/` (3–4 trimmed real match JSONs: a super-over tie, a no result, a D/L match, a 2024 match with an impact player), `tests/test_ingest.py`
- Output (committed): `data/processed/matches.csv`, `data/processed/player_innings.csv`, `data/processed/players.csv`

**Interfaces:**
- Consumes: `normalise_team`, `normalise_venue`, `RAW_DIR`.
- Produces:
  - `parse_match(raw: dict, match_id: str) -> tuple[dict, list[dict]]` — match row + player-innings rows.
  - `build(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> None`.
  - `PROCESSED_DIR = Path("data/processed")`.
  - `matches.csv` columns: `match_id, date (ISO), season (int, year of first date), venue, city, team1, team2, toss_winner, toss_decision ("bat"|"field"), winner ("" if none), result ("normal"|"tie"|"no_result"), method ("" or e.g. "D/L"), xi1, xi2 (";"-joined player IDs of everyone who took part, incl. impact sub), impact1, impact2 (player ID or "")`. Sorted by `date, match_id`.
  - `player_innings.csv` columns: `match_id, player_id, team, runs, balls_faced, dismissed (0/1), balls_bowled, runs_conceded, wickets`. One row per player who took part, zeros if they did not bat/bowl.
  - `players.csv`: `player_id, name`.

Delivery accounting (Cricsheet conventions): ball faced unless `extras.wides`; legal ball bowled unless wides or noballs; runs conceded = `runs.batter + extras.wides + extras.noballs`; bowler wicket unless `kind` in `{"run out","retired hurt","retired out","obstructing the field"}`. Tie → `winner = outcome.eliminator`.

- [ ] **Step 1: Write failing tests** against fixtures:
  - `test_super_over_winner` — `result == "tie"`, `winner` == eliminator team code.
  - `test_no_result` — `result == "no_result"`, `winner == ""`.
  - `test_dl_method` — `method == "D/L"`.
  - `test_impact_player_listed` — 2024 fixture: `impact1` non-empty and contained in `xi1.split(";")`.
  - `test_season_from_date` — fixture with `info.season == "2020/21"` and date in 2020 → `season == 2020`.
  - `test_batting_totals_match_scorecard` — sum of `runs` for team1 batters + extras equals innings total computed from deliveries.
  - `test_wides_not_balls_faced` — hand-built 2-delivery raw dict (one wide, one dot) → batter `balls_faced == 1`, bowler `balls_bowled == 1`, `runs_conceded == 1`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement `parse_match` and `build`.
- [ ] **Step 4:** Run → PASS. Run `python -m ipl.ingest`. Sanity-print: matches per season (2020 and 2021 separate, ~60 each), no team outside known codes, distinct venues used since 2023 (eyeball for duplicates; add aliases to Task 2 if found).
- [ ] **Step 5:** Commit code + `data/processed/*.csv`: `feat: ingest Cricsheet IPL JSON into processed CSVs`.

### Task 4: Player ratings

**Files:**
- Create: `ipl/ratings.py`, `tests/test_ratings.py`

**Interfaces:**
- Produces: `class PlayerRatings` with:
  - `update(rows: Iterable[dict]) -> None` — add one match's `player_innings` rows (also updates league totals).
  - `bat(player_id: str) -> float` — expected runs per innings.
  - `bowl(player_id: str) -> float` — expected runs saved per match vs league average.
  - `matches(player_id: str) -> int`.
  - `"debutant"` and unknown IDs return the prior (bat = league runs/innings × `DEBUT_DISCOUNT=0.8`, bowl = 0.0, matches = 0).

Formulas (empirical-Bayes shrinkage toward league averages; constants at module top):
```
rpb      = (runs + K_BALLS*league_rpb) / (balls_faced + K_BALLS)          K_BALLS = 60
bpi      = (balls_faced + K_INN*league_bpi) / (innings + K_INN)           K_INN = 5   (innings = matches with balls_faced>0)
bat      = rpb * bpi
econ     = (runs_conceded + K_BOWL*league_econ) / (balls_bowled + K_BOWL) K_BOWL = 120   (runs per ball)
wpb      = (wickets + K_BOWL*league_wpb) / (balls_bowled + K_BOWL)
bowl     = 24 * ((league_econ - econ) + RUNS_PER_WICKET * (wpb - league_wpb))   RUNS_PER_WICKET = 20
```
Only players with `balls_bowled > 0` career get a non-zero bowl rating. (24 = a full 4-over spell.)

- [ ] **Step 1: Write failing tests:**
  - `test_unknown_player_gets_prior` — fresh ratings after one league update; `bowl("nobody") == 0.0`, `matches("debutant") == 0`.
  - `test_shrinkage_tames_small_samples` — player A: 3 balls, 18 runs; player B: 600 balls, 900 runs. `bat` of A < `bat` of B.
  - `test_good_bowler_positive` — economy well below league with many balls → `bowl > 0`; expensive bowler → `bowl < 0`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS. Commit `feat: shrunk player batting and bowling ratings`.

### Task 5: Chronological feature engine

**Files:**
- Create: `ipl/features.py`, `tests/test_features.py`

**Interfaces:**
- Consumes: `PlayerRatings`, `HOME_VENUES`, CSVs from Task 3.
- Produces:
  - `FEATURES: list[str]` in this order: `elo_diff, form_diff, season_winpct_diff, h2h_team1_winpct, venue_winpct_diff, is_home_team1, is_home_team2, toss_won_team1, toss_bat, venue_chase_winpct, xi_bat_diff, xi_bowl_diff, xi_exp_diff`.
  - `@dataclass MatchContext: team1, team2, venue, season: int, toss_winner, toss_decision, xi1: list[str], xi2: list[str]`.
  - `class FeatureEngine(elo_k: float = 24, elo_regress: float = 0.25)`:
    - `features(ctx: MatchContext) -> dict[str, float]` — from current state only, keys == `FEATURES`.
    - `update(match_row: dict, innings_rows: list[dict]) -> None` — apply result; no-result matches update nothing except player ratings.
    - `elo_prob(team1, team2) -> float`.
  - `build_feature_table(matches: pd.DataFrame, innings: pd.DataFrame, engine: FeatureEngine) -> pd.DataFrame` — one row per match: `match_id, season, team1, team2, toss_winner, winner, result` + `FEATURES` + `team1_won`; emits then updates per match.
  - `swap(row: dict) -> dict` — orientation flip: negates `*_diff`, `h2h_team1_winpct → 1-x`, swaps `is_home_*`, `toss_won_team1 → 1-x`, `team1_won → 1-x`; `toss_bat`, `venue_chase_winpct` unchanged.

Shrinkage for win rates: `(wins + 2*0.5) / (games + 2)` (two pseudo-games). `venue_chase_winpct` shrinks toward the running league-wide chase win rate instead: `(chase_wins + 5*league_chase) / (games + 5)`. Elo: start 1500, expected = `1/(1+10**((r2-r1)/400))`, at first match of each new season `r = 1500 + (1-elo_regress)*(r-1500)`. `xi_bat_diff` = top-7 `bat` sum diff; `xi_bowl_diff` = top-5 `bowl` sum diff; `xi_exp_diff` = median `matches` diff. Form = last 5 decided matches, shrunk.

- [ ] **Step 1: Write failing tests:**
  - `test_no_leakage` — on the real processed CSVs: `build_feature_table` on first N=400 matches equals rows 0..399 of the table built on all matches (`pd.testing.assert_frame_equal`).
  - `test_first_meeting_is_neutral` — fresh engine: `h2h_team1_winpct == 0.5`, `venue_winpct_diff == 0.0`, `elo_diff == 0.0`.
  - `test_no_nan_features` — full table has no NaN in `FEATURES`.
  - `test_swap_is_involution` — `swap(swap(r)) == r` for a sample row.
  - `test_winner_gains_elo` — after `update` with team1 winning, `elo_prob(team1, team2) > 0.5`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS. Commit `feat: chronological leakage-free feature engine`.

### Task 6: Training, evaluation, artifacts

**Files:**
- Create: `ipl/train.py`, `tests/test_train.py`
- Output (committed): `artifacts/model.joblib`, `artifacts/metadata.json`, `artifacts/metrics.json`

**Interfaces:**
- Consumes: `FeatureEngine`, `build_feature_table`, `swap`, `FEATURES`.
- Produces:
  - `TRAIN_LAST_SEASON = 2024`.
  - `augment(df: pd.DataFrame) -> pd.DataFrame` — original + swapped rows, `match_id` kept for grouping.
  - `season_folds(df) -> list[tuple[np.ndarray, np.ndarray]]` — for each training season s ≥ 2012: train idx = seasons < s, val idx = season s.
  - `baselines(test: pd.DataFrame) -> dict[str, float]` — accuracy of `coin_flip` (0.5), `toss_winner`, `higher_elo`, `better_form`, `home_team` (only matches with exactly one home side; report n).
  - `bootstrap_ci(y_true, y_pred, n=2000, seed=42) -> tuple[float, float]`.
  - `main()` writes artifacts.
  - `metadata.json`: `{features: FEATURES, elo_k, elo_regress, params, train_seasons: [min,max], test_seasons: [...], n_train, n_test, data_last_date}`.
  - `metrics.json`: `{test: {accuracy, accuracy_ci95, log_loss, brier, roc_auc, n}, baselines: {...}, calibration: [{bin_low, bin_high, mean_pred, actual, n}], feature_importance: [{feature, importance, std}] (permutation, test set), cv_best: {params, log_loss}, data_range, note: "Held-out seasons; served model refit on all data."}`.

Procedure in `main()`:
1. Pick `elo_k ∈ {16,24,32}`, `elo_regress ∈ {0,0.25,0.5}` by log-loss of `elo_prob` on training seasons only.
2. Build feature table with chosen Elo params; drop `result == "no_result"`.
3. Grid search on augmented training rows with `season_folds`, scoring log-loss: `n_estimators ∈ {300, 600}`, `max_depth ∈ {4, 6, 8, None}`, `min_samples_leaf ∈ {5, 10, 20}`, `max_features ∈ {"sqrt", 0.5}`.
4. Fit best on augmented train; predict test as mean of `p(row)` and `1 - p(swap(row))`; compute metrics + baselines + permutation importance.
5. Refit on augmented train+test; save.

- [ ] **Step 1: Write failing tests:**
  - `test_folds_never_see_future` — for every fold, `max(train seasons) < min(val seasons)`.
  - `test_augment_doubles_and_balances` — `len == 2*n`, `team1_won.mean() == 0.5`.
  - `test_baseline_toss` — 4-row toy frame where toss winner wins 3 → `baselines(...)["toss_winner"] == 0.75`.
  - `test_bootstrap_ci_contains_point` — lower ≤ accuracy ≤ upper.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Run `python -m ipl.train` (background, may take minutes). Read `metrics.json`; report test accuracy, CI and baselines to the user honestly before moving on.
- [ ] **Step 6:** Commit code + artifacts: `feat: season-CV tuned random forest with baselines and metrics`.

### Task 7: Predictor (serving logic)

**Files:**
- Create: `ipl/predict.py`, `tests/test_predict.py`

**Interfaces:**
- Consumes: artifacts, processed CSVs, `FeatureEngine`, `MatchContext`, `swap`, `ACTIVE_TEAMS`, `HOME_VENUES`.
- Produces: `class Predictor`:
  - `Predictor.load(artifacts_dir=Path("artifacts"), processed_dir=PROCESSED_DIR) -> Predictor` — loads model, replays `build_feature_table` over all matches with metadata Elo params to reach latest state.
  - `teams() -> list[dict]` (`code, name`), `venues() -> list[str]` (used since 2022).
  - `squad(team: str) -> list[dict]` — `player_id, name, in_last_xi: bool, is_last_impact: bool`, players for that team in the latest season.
  - `search_players(q: str, limit: int = 20) -> list[dict]` — case-insensitive substring on name.
  - `known_player(pid: str) -> bool` (True for `"debutant"`).
  - `predict(ctx: MatchContext) -> dict` — `{winner, team1_prob, team2_prob, features: {...}}`, averaging both orientations.
  - `metrics() -> dict` — `metrics.json` contents.

- [ ] **Step 1: Write failing tests** (load real artifacts once via module fixture):
  - `test_probs_sum_to_one`.
  - `test_orientation_symmetric` — `predict(ctx).team1_prob == pytest.approx(predict(swapped ctx).team2_prob)`.
  - `test_squad_has_last_xi` — `sum(in_last_xi) >= 11` for every active team.
  - `test_debutant_xi_predicts` — XI of 11 `"debutant"` works, no exception.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS. Commit `feat: predictor that replays engine state for serving`.

### Task 8: FastAPI app

**Files:**
- Create: `app/__init__.py`, `app/main.py`, `tests/test_api.py`

**Interfaces:**
- Consumes: `Predictor`.
- Produces routes exactly as spec table: `GET /api/teams`, `GET /api/venues`, `GET /api/teams/{team}/squad`, `GET /api/players?q=`, `POST /api/predict`, `GET /api/model`; `/` serves `web/index.html`; `/static` mounts `web/`.
- `PredictRequest` (pydantic): `team1, team2, venue, toss_winner, toss_decision: Literal["bat","field"], xi1: list[str], xi2: list[str], impact1: str | None = None, impact2: str | None = None`. `model_validator` rules: teams distinct and in `ACTIVE_TEAMS`; venue in `predictor.venues()`; toss_winner ∈ {team1, team2}; each XI length 11; non-debutant IDs unique within and across XIs; impact not in own XI; all IDs `known_player`. Impact player, if given, is appended to its XI for feature building.
- Predictor created once in FastAPI `lifespan`, stored on `app.state`.

- [ ] **Step 1: Write failing tests** with `TestClient`:
  - `test_teams_lists_ten`.
  - `test_predict_happy_path` — use `squad()` last XIs for CSK and MI → 200, probabilities sum to 1, winner ∈ {CSK, MI}.
  - `test_same_team_422`, `test_toss_winner_not_playing_422`, `test_xi_wrong_size_422`, `test_player_in_both_xis_422`, `test_impact_in_own_xi_422`, `test_unknown_player_422`, `test_unknown_team_squad_404`.
  - `test_model_endpoint_matches_file` — response == `json.load(open("artifacts/metrics.json"))`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS. Commit `feat: FastAPI JSON API with validated prediction endpoint`.

### Task 9: Web UI

**Files:**
- Create: `web/index.html`, `web/app.js`, `web/style.css`

**Interfaces:**
- Consumes: the API from Task 8 only (no hardcoded numbers).

Layout per spec sketch. Behaviour:
- Team select → fetch squad → fill XI chips (11 with `in_last_xi`) + impact slot (`is_last_impact`). Toss winner options = the two chosen teams.
- Chip × removes; "Add player" dropdown: squad first, search box (`/api/players?q=`, debounced 250 ms), "Uncapped debutant".
- Predict button disabled unless both XIs have 11 and all selects filled. Show API 422 `detail` messages inline.
- Result: winner, probability bar, table of feature values with plain-English labels.
- Model card from `/api/model`: test accuracy ± CI, baselines bar comparison, calibration table, top features, data range, the "held-out" note.
- Responsive to 375 px width; vanilla JS, no CDN dependencies.

- [ ] **Step 1:** Build page. **Step 2:** Run `uvicorn app.main:app --reload` via a `.claude/launch.json` preview config; in the browser pane: pick two teams, check XI auto-fills, remove/add a player, predict, check result + model card render, check console has no errors, check 375 px width. **Step 3:** Commit `feat: static web UI for predictions and model card`.

### Task 10: README and final check

**Files:**
- Create: `README.md`

- [ ] **Step 1:** README sections: what it does; quick start (venv, `pip install`, `uvicorn app.main:app`); rebuild pipeline (`python -m ipl.download`, `python -m ipl.ingest`, `python -m ipl.train`); data source + licence note (Cricsheet); method (leakage rule, features table with one-line justifications, player rating formulas, orientation augmentation, season CV, test split); results table copied from `metrics.json` with baselines and CI; limitations (IPL-only player history, small test set, T20 randomness); likely viva questions with short answers.
- [ ] **Step 2:** Run full `pytest -v` → all PASS. Fresh-clone check: `git clone` the branch to a temp dir, create venv, install, start app, hit `/api/teams` (proves processed data + artifacts are committed).
- [ ] **Step 3:** Commit `docs: README with method, results and viva notes`.
