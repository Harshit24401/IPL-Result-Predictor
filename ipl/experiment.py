"""Improvement round: compare model variants WITHOUT touching the test seasons.

Protocol (so the final test number stays honest):
- Dev seasons are 2023 and 2024: the Impact Player era inside the training years.
  For each dev season s we train on seasons < s and score on s. Scores are pooled.
- A secondary check pools 2019-2022 the same way, to catch variants that only got
  lucky on two seasons.
- The test seasons (2025+) are never loaded into a score here.
- The winner is the variant with the lowest pooled dev log-loss. Log-loss rewards
  well-calibrated probabilities, not just right/wrong calls, and is less noisy than
  accuracy on ~145 matches.

Every variant and its scores are written to reports/experiments.csv, so the write-up
can show what was tried, including what did not work.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss

from ipl.features import FEATURES, FeatureEngine, build_feature_table, load_processed
from ipl.train import (FIRST_TRAIN_SEASON, RANDOM_STATE, _decided, augment, baselines, predict_both_ways,
                       recency_weights)

DEV_SEASONS = [2023, 2024]
SECONDARY_SEASONS = [2019, 2020, 2021, 2022]
ELO_TUNE_LAST = 2022  # Elo settings for the dev round are picked on seasons <= 2022 only

BASE13 = FEATURES[:13]
FEATURE_SETS = {
    "base13": BASE13,
    "base+nrr": BASE13 + ["nrr_diff"],
    "base+recent": BASE13 + ["xi_bat_recent_diff", "xi_bowl_recent_diff"],
    "all16": FEATURES,
    "compact": ["elo_diff", "nrr_diff", "form_diff", "xi_bat_diff", "xi_bowl_diff", "xi_bat_recent_diff",
                "xi_bowl_recent_diff", "toss_won_team1", "toss_bat", "venue_chase_winpct",
                "is_home_team1", "is_home_team2"],
    "team_only": ["elo_diff", "nrr_diff", "form_diff", "season_winpct_diff", "toss_won_team1", "toss_bat",
                  "venue_chase_winpct", "is_home_team1", "is_home_team2"],
}
HALF_LIVES = [None, 4, 2]
ELO_MOV = [0.0, 1.0]
RF_VARIANTS = [{"max_depth": 3}, {"max_depth": 5}]
RF_FIXED = {"n_estimators": 400, "min_samples_leaf": 20, "max_features": "sqrt"}


def pick_elo(matches, innings, mov: float) -> dict:
    best, best_loss = None, np.inf
    for k in [16, 24, 32]:
        for reg in [0.0, 0.25, 0.5]:
            t = _decided(build_feature_table(matches, innings, FeatureEngine(k, reg, mov)))
            t = t[(t.season >= FIRST_TRAIN_SEASON) & (t.season <= ELO_TUNE_LAST)]
            loss = log_loss(t.team1_won, 1 / (1 + 10 ** (-t.elo_diff / 400)), labels=[0, 1])
            if loss < best_loss:
                best, best_loss = {"elo_k": k, "elo_regress": reg, "elo_mov": mov}, loss
    return best


def score(table: pd.DataFrame, feats: list[str], half_life, rf: dict, seasons: list[int]) -> dict:
    ys, ps = [], []
    for s in seasons:
        tr = augment(table[(table.season >= FIRST_TRAIN_SEASON) & (table.season < s)].reset_index(drop=True))
        ev = table[table.season == s].reset_index(drop=True)
        model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **RF_FIXED, **rf)
        model.fit(tr[feats], tr.team1_won.astype(int),
                  sample_weight=recency_weights(tr.season, s - 1, half_life))
        ps.append(predict_both_ways(model, ev, feats))
        ys.append(ev.team1_won.astype(int).to_numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {"log_loss": log_loss(y, p, labels=[0, 1]), "accuracy": accuracy_score(y, p > 0.5), "n": len(y)}


def main() -> None:
    matches, innings = load_processed()
    tables = {}
    for mov in ELO_MOV:
        elo = pick_elo(matches, innings, mov)
        print("elo", elo)
        tables[mov] = (elo, _decided(build_feature_table(matches, innings, FeatureEngine(**elo))))

    dev_rows = tables[0.0][1][tables[0.0][1].season.isin(DEV_SEASONS)]
    print("dev baselines", baselines(dev_rows))

    results = []
    for (fs_name, feats), hl, mov, rf in itertools.product(FEATURE_SETS.items(), HALF_LIVES, ELO_MOV, RF_VARIANTS):
        elo, table = tables[mov]
        dev = score(table, feats, hl, rf, DEV_SEASONS)
        sec = score(table, feats, hl, rf, SECONDARY_SEASONS)
        row = {"features": fs_name, "half_life": hl, **elo, **rf,
               "dev_log_loss": dev["log_loss"], "dev_accuracy": dev["accuracy"], "dev_n": dev["n"],
               "sec_log_loss": sec["log_loss"], "sec_accuracy": sec["accuracy"], "sec_n": sec["n"]}
        results.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    out = pd.DataFrame(results).sort_values("dev_log_loss")
    Path("reports").mkdir(exist_ok=True)
    out.to_csv("reports/experiments.csv", index=False)
    print(out.head(10).to_string())


if __name__ == "__main__":
    main()
