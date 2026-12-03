import numpy as np
import pandas as pd

from ipl.features import FEATURES
from ipl.train import augment, baselines, bootstrap_ci, season_folds


def toy(n_per_season=6, seasons=range(2009, 2016)):
    rng = np.random.default_rng(0)
    rows = []
    for s in seasons:
        for k in range(n_per_season):
            r = {f: float(rng.normal()) for f in FEATURES}
            r.update(is_home_team1=0.0, is_home_team2=0.0, toss_won_team1=float(k % 2),
                     h2h_team1_winpct=0.5, match_id=f"{s}-{k}", season=s, team1="CSK", team2="MI",
                     toss_winner="CSK", winner="CSK" if k % 3 else "MI")
            r["team1_won"] = float(r["winner"] == "CSK")
            rows.append(r)
    return pd.DataFrame(rows)


def test_folds_never_see_future():
    df = augment(toy())
    folds = season_folds(df)
    assert len(folds) > 0
    for tr, va in folds:
        assert df.season.iloc[tr].max() < df.season.iloc[va].min()
        assert df.season.iloc[va].nunique() == 1


def test_augment_doubles_and_balances():
    df = toy()
    aug = augment(df)
    assert len(aug) == 2 * len(df)
    assert aug.team1_won.mean() == 0.5
    # both copies of a match carry the same match_id, so a fold can never split them
    assert (aug.groupby("match_id").size() == 2).all()


def test_baseline_toss():
    df = pd.DataFrame({
        "team1": ["CSK"] * 4, "team2": ["MI"] * 4, "toss_winner": ["CSK", "CSK", "MI", "MI"],
        "winner": ["CSK", "CSK", "MI", "CSK"], "elo_diff": [1.0, -1.0, 1.0, 0.0],
        "form_diff": [0.0] * 4, "is_home_team1": [1.0, 0.0, 0.0, 0.0], "is_home_team2": [0.0] * 4,
    })
    df["team1_won"] = (df.winner == df.team1).astype(float)
    b = baselines(df)
    assert b["toss_winner"] == 0.75
    assert b["coin_flip"] == 0.5
    assert b["higher_elo"] == (1 + 0 + 0 + 0.5) / 4  # a tie in Elo counts as a coin flip
    assert b["home_team"] == 1.0 and b["home_team_n"] == 1


def test_bootstrap_ci_contains_point():
    y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0] * 10)
    p = np.array([1, 0, 0, 1, 0, 1, 1, 1, 1, 0] * 10)
    lo, hi = bootstrap_ci(y, p)
    acc = (y == p).mean()
    assert lo <= acc <= hi and lo < hi
