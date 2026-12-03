import pytest

from ipl.features import MatchContext
from ipl.names import ACTIVE_TEAMS
from ipl.predict import Predictor


@pytest.fixture(scope="module")
def pred():
    return Predictor.load()


def last_xi(pred, team):
    return [p["player_id"] for p in pred.squad(team) if p["in_last_xi"]]


def ctx(pred, t1="CSK", t2="MI", toss="CSK"):
    return MatchContext(team1=t1, team2=t2, venue="Wankhede Stadium, Mumbai", season=pred.season,
                        toss_winner=toss, toss_decision="field", xi1=last_xi(pred, t1), xi2=last_xi(pred, t2))


def test_probs_sum_to_one(pred):
    r = pred.predict(ctx(pred))
    assert r["team1_prob"] + r["team2_prob"] == pytest.approx(1.0)
    assert r["winner"] in ("CSK", "MI")
    assert set(r["features"]) == set(pred.features)


def test_orientation_symmetric(pred):
    a = pred.predict(ctx(pred, "CSK", "MI", "CSK"))
    b = pred.predict(ctx(pred, "MI", "CSK", "CSK"))
    assert a["team1_prob"] == pytest.approx(b["team2_prob"])


def test_squad_has_last_xi(pred):
    for t in ACTIVE_TEAMS:
        xi = last_xi(pred, t)
        assert 11 <= len(xi) <= 12, t
        assert all(pred.known_player(p) for p in xi)


def test_debutant_xi_predicts(pred):
    c = ctx(pred)
    c.xi1 = ["debutant"] * 11
    r = pred.predict(c)
    assert 0 < r["team1_prob"] < 1


def test_search_players(pred):
    hits = pred.search_players("dhoni")
    assert any("Dhoni" in h["name"] for h in hits)
    assert pred.known_player("debutant") and not pred.known_player("zzzz")


def test_teams_and_venues(pred):
    assert [t["code"] for t in pred.teams()] == ACTIVE_TEAMS
    assert "Wankhede Stadium, Mumbai" in pred.venues()
    assert pred.metrics()["test"]["n"] > 0


def test_serves_next_season_once_last_season_is_over():
    import datetime
    p = Predictor.load(today=datetime.date(2026, 12, 1))  # data ends 2026-05-31: season over
    assert p.season == 2027
    c = ctx(p)
    f = p.predict(c)["features"]
    assert f["season_winpct_diff"] == 0.0  # nobody has played in 2027 yet


def test_serves_current_season_mid_season():
    import datetime
    p = Predictor.load(today=datetime.date(2026, 6, 5))
    assert p.season == 2026


def test_metrics_has_dev_baselines(pred):
    dev = pred.metrics()["dev_baselines"]
    assert dev["seasons"] == [2023, 2024] and 0 < dev["higher_elo"] < 1
