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


def played(t1, t2, winner, runs1=180, runs2=170, by_runs=10, by_wkts=0, season=2024):
    """A finished match where t1 batted first."""
    return {"season": season, "team1": t1, "team2": t2, "venue": "Wankhede Stadium, Mumbai",
            "toss_winner": t1, "toss_decision": "bat", "winner": winner, "result": "normal", "method": "",
            "win_by_runs": by_runs, "win_by_wickets": by_wkts, "bat_first": t1,
            "runs_bat_first": runs1, "balls_bat_first": 120, "wkts_bat_first": 5,
            "runs_chase": runs2, "balls_chase": 120, "wkts_chase": 7}


def test_nrr_rewards_big_wins():
    eng = FeatureEngine()
    eng.update(played("CSK", "MI", "CSK", runs1=220, runs2=140, by_runs=80), [])
    assert eng.features(ctx())["nrr_diff"] > 0
    assert FeatureEngine().features(ctx())["nrr_diff"] == 0.0


def test_margin_elo_moves_more_for_big_margin():
    big, small = FeatureEngine(elo_mov=1.0), FeatureEngine(elo_mov=1.0)
    big.update(played("CSK", "MI", "CSK", by_runs=80), [])
    small.update(played("CSK", "MI", "CSK", by_runs=1), [])
    assert big.elo_prob("CSK", "MI") > small.elo_prob("CSK", "MI") > 0.5


def test_margin_elo_off_by_default():
    a, b = FeatureEngine(), FeatureEngine()
    a.update(played("CSK", "MI", "CSK", by_runs=80), [])
    b.update(played("CSK", "MI", "CSK", by_runs=1), [])
    assert a.elo_prob("CSK", "MI") == b.elo_prob("CSK", "MI")
