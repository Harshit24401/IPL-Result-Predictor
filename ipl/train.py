"""Train and honestly evaluate the RandomForest.

Evaluation design (the part examiners will poke at):
- Time split, never random. Train on seasons <= 2024, test on 2025+ which the model
  never sees during tuning. A random split would let the model train on a match from
  May 2025 and be tested on one from April 2025: that is peeking at the future.
- Hyperparameters are chosen by season-by-season cross-validation inside the training
  years: train on seasons < s, validate on season s, for each s.
- Orientation augmentation: every training match appears twice, once from each team's
  side, with the label flipped. Otherwise the model could learn "Cricsheet's team1 tends
  to be X" instead of cricket. Both copies share a match_id and a season, so they always
  land in the same fold.
- The model is compared with simple baselines on the same test matches. Beating
  "the toss winner wins" or "the higher-rated team wins" is the real claim.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV

from ipl.features import FEATURES, FeatureEngine, build_feature_table, load_processed, swap

TRAIN_LAST_SEASON = 2024
FIRST_TRAIN_SEASON = 2009  # 2008 rows have no history at all: every feature is a prior
FIRST_CV_SEASON = 2012  # need a few seasons of training data before the first validation fold
ARTIFACTS = Path("artifacts")
RANDOM_STATE = 42

ELO_GRID = {"elo_k": [16, 24, 32], "elo_regress": [0.0, 0.25, 0.5]}
RF_GRID = {
    "n_estimators": [300, 600],
    "max_depth": [4, 6, 8, None],
    "min_samples_leaf": [5, 10, 20],
    "max_features": ["sqrt", 0.5],
}
CALIBRATION_EDGES = [0.0, 0.35, 0.45, 0.55, 0.65, 1.0]


def augment(df: pd.DataFrame) -> pd.DataFrame:
    swapped = pd.DataFrame([swap(r) for r in df.to_dict("records")], columns=df.columns)
    return pd.concat([df, swapped], ignore_index=True)


def season_folds(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    seasons = df["season"].to_numpy()
    folds = []
    for s in sorted(set(seasons)):
        if s < FIRST_CV_SEASON:
            continue
        tr, va = np.where(seasons < s)[0], np.where(seasons == s)[0]
        if len(tr) and len(va):
            folds.append((tr, va))
    return folds


def _acc_with_ties(score: pd.Series, y: pd.Series) -> float:
    """Predict team1 when score > 0, team2 when < 0; an exact tie scores 0.5 (coin flip)."""
    pred = np.sign(score.to_numpy())
    correct = np.where(pred == 0, 0.5, ((pred > 0).astype(float) == y.to_numpy()).astype(float))
    return float(correct.mean())


def baselines(test: pd.DataFrame) -> dict[str, float]:
    y = test["team1_won"]
    home = test[(test.is_home_team1 + test.is_home_team2) == 1]
    return {
        "coin_flip": 0.5,
        "toss_winner": float((test.toss_winner == test.winner).mean()),
        "higher_elo": _acc_with_ties(test.elo_diff, y),
        "better_form": _acc_with_ties(test.form_diff, y),
        "home_team": float(((home.is_home_team1 == 1) == (home.team1_won == 1)).mean()) if len(home) else None,
        "home_team_n": int(len(home)),
    }


def bootstrap_ci(y_true, y_pred, n: int = 2000, seed: int = RANDOM_STATE) -> tuple[float, float]:
    """95% interval for accuracy by resampling test matches with replacement.
    With ~150 test matches the interval is wide (several points); saying so is honest."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n, len(y_true)))
    accs = (y_true[idx] == y_pred[idx]).mean(axis=1)
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def predict_both_ways(model, df: pd.DataFrame) -> np.ndarray:
    """P(team1 wins), averaged over both orientations so the answer cannot depend on
    which team was typed first."""
    p = model.predict_proba(df[FEATURES])[:, 1]
    sw = pd.DataFrame([swap(r) for r in df[FEATURES].to_dict("records")])
    p_sw = model.predict_proba(sw[FEATURES])[:, 1]
    return (p + (1 - p_sw)) / 2


def _decided(table: pd.DataFrame) -> pd.DataFrame:
    return table.dropna(subset=["team1_won"]).reset_index(drop=True)


def choose_elo(matches, innings) -> tuple[dict, float]:
    """Pick Elo K and season regression by how well Elo alone predicts TRAINING seasons."""
    best, best_loss = None, np.inf
    for k in ELO_GRID["elo_k"]:
        for reg in ELO_GRID["elo_regress"]:
            t = _decided(build_feature_table(matches, innings, FeatureEngine(k, reg)))
            t = t[(t.season >= FIRST_TRAIN_SEASON) & (t.season <= TRAIN_LAST_SEASON)]
            p = 1 / (1 + 10 ** (-t.elo_diff / 400))
            loss = log_loss(t.team1_won, p, labels=[0, 1])
            if loss < best_loss:
                best, best_loss = {"elo_k": k, "elo_regress": reg}, loss
    return best, float(best_loss)


def calibration(y, p) -> list[dict]:
    out = []
    for lo, hi in zip(CALIBRATION_EDGES[:-1], CALIBRATION_EDGES[1:]):
        mask = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if mask.sum():
            out.append({"bin_low": lo, "bin_high": hi, "mean_pred": float(p[mask].mean()),
                        "actual": float(np.asarray(y)[mask].mean()), "n": int(mask.sum())})
    return out


def main() -> None:
    matches, innings = load_processed()
    elo, elo_loss = choose_elo(matches, innings)
    print("elo params", elo, round(elo_loss, 4))

    table = _decided(build_feature_table(matches, innings, FeatureEngine(**elo)))
    train = table[(table.season >= FIRST_TRAIN_SEASON) & (table.season <= TRAIN_LAST_SEASON)].reset_index(drop=True)
    test = table[table.season > TRAIN_LAST_SEASON].reset_index(drop=True)
    train_aug = augment(train)

    search = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE),
        RF_GRID, scoring="neg_log_loss", cv=season_folds(train_aug), n_jobs=-1, refit=True,
    )
    search.fit(train_aug[FEATURES], train_aug["team1_won"].astype(int))
    model = search.best_estimator_
    print("best params", search.best_params_, round(-search.best_score_, 4))

    # ---- the one and only look at the test seasons ----
    y = test["team1_won"].astype(int).to_numpy()
    p = predict_both_ways(model, test)
    pred = (p > 0.5).astype(int)
    lo, hi = bootstrap_ci(y, pred)
    test_aug = augment(test)
    imp = permutation_importance(model, test_aug[FEATURES], test_aug["team1_won"].astype(int),
                                 scoring="neg_log_loss", n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1)
    metrics = {
        "test": {
            "accuracy": float(accuracy_score(y, pred)), "accuracy_ci95": [lo, hi],
            "log_loss": float(log_loss(y, p, labels=[0, 1])), "brier": float(brier_score_loss(y, p)),
            "roc_auc": float(roc_auc_score(y, p)), "n": int(len(y)),
        },
        "baselines": baselines(test),
        "calibration": calibration(y, p),
        "feature_importance": sorted(
            [{"feature": f, "importance": float(m), "std": float(s)}
             for f, m, s in zip(FEATURES, imp.importances_mean, imp.importances_std)],
            key=lambda d: -d["importance"]),
        "cv_best": {"params": search.best_params_, "log_loss": float(-search.best_score_)},
        "elo": {**elo, "train_log_loss": elo_loss},
        "data_range": {"first_date": matches.date.min(), "last_date": matches.date.max(),
                       "matches": int(len(matches))},
        "train_seasons": [FIRST_TRAIN_SEASON, TRAIN_LAST_SEASON],
        "test_seasons": sorted(int(s) for s in test.season.unique()),
        "note": "Test metrics are on held-out seasons the model never saw while being tuned. "
                "The served model is then refit on all seasons with the same settings.",
    }
    print(json.dumps(metrics["test"], indent=1), json.dumps(metrics["baselines"], indent=1))

    # ---- refit on everything for serving (same hyperparameters) ----
    full_aug = augment(table[table.season >= FIRST_TRAIN_SEASON].reset_index(drop=True))
    final = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **search.best_params_)
    final.fit(full_aug[FEATURES], full_aug["team1_won"].astype(int))

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(final, ARTIFACTS / "model.joblib", compress=3)
    metadata = {"features": FEATURES, **elo, "params": search.best_params_,
                "train_seasons": [FIRST_TRAIN_SEASON, TRAIN_LAST_SEASON],
                "test_seasons": metrics["test_seasons"], "n_train": int(len(train)), "n_test": int(len(test)),
                "data_last_date": matches.date.max(), "sklearn_version": sklearn.__version__}
    (ARTIFACTS / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
