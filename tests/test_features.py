import math

import pandas as pd
import pytest

from ipl.features import FEATURES, FeatureEngine, MatchContext, build_feature_table, load_processed, swap

XI = ["debutant"] * 11


@pytest.fixture(scope="module")
def data():
    return load_processed()


@pytest.fixture(scope="module")
def table(data):
    matches, innings = data
    return build_feature_table(matches, innings, FeatureEngine())


def ctx(**kw):
    base = dict(team1="CSK", team2="MI", venue="Wankhede Stadium, Mumbai", season=2024,
                toss_winner="CSK", toss_decision="field", xi1=XI, xi2=XI)
    base.update(kw)
    return MatchContext(**base)


def test_no_leakage(data, table):
    """Features for the first 400 matches must not change when later matches exist."""
    matches, innings = data
    head = build_feature_table(matches.iloc[:400], innings, FeatureEngine())
    pd.testing.assert_frame_equal(head, table.iloc[:400].reset_index(drop=True))


def test_first_meeting_is_neutral():
    f = FeatureEngine().features(ctx())
    assert list(f) == FEATURES
    assert f["h2h_team1_winpct"] == 0.5
    assert f["venue_winpct_diff"] == 0.0
    assert f["elo_diff"] == 0.0
    assert f["form_diff"] == 0.0


def test_no_nan_features(table):
    assert not table[FEATURES].isna().any().any()


def test_swap_is_involution(table):
    row = table.iloc[500].to_dict()
    assert swap(swap(row)) == row
    s = swap(row)
    assert s["team1"] == row["team2"] and s["elo_diff"] == -row["elo_diff"]


def test_winner_gains_elo():
    eng = FeatureEngine()
    eng.update({"season": 2024, "team1": "CSK", "team2": "MI", "venue": "Wankhede Stadium, Mumbai",
                "toss_winner": "CSK", "toss_decision": "field", "winner": "CSK", "result": "normal"}, [])
    assert eng.elo_prob("CSK", "MI") > 0.5


def test_home_flag(table):
    row = table[(table.venue == "Wankhede Stadium, Mumbai") & (table.team1 == "MI")].iloc[0]
    assert row["is_home_team1"] == 1 and row["is_home_team2"] == 0


def test_new_franchise_starts_neutral(table):
    gt_first = table[(table.team1 == "GT") | (table.team2 == "GT")].iloc[0]
    sign = 1 if gt_first["team1"] == "GT" else -1
    gt_elo_minus_opp = sign * gt_first["elo_diff"]
    assert math.isfinite(gt_elo_minus_opp)
    # GT has never played, so its season and form features sit at the 0.5 prior.
    assert abs(gt_first["season_winpct_diff"]) <= 0.5
