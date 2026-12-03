import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def xi_and_impact(client, team):
    squad = client.get(f"/api/teams/{team}/squad").json()
    impact = next((p["player_id"] for p in squad if p["is_last_impact"]), None)
    xi = [p["player_id"] for p in squad if p["in_last_xi"] and p["player_id"] != impact][:11]
    return xi, impact


def body(client, **over):
    xi1, im1 = xi_and_impact(client, "CSK")
    xi2, im2 = xi_and_impact(client, "MI")
    b = {"team1": "CSK", "team2": "MI", "venue": "Wankhede Stadium, Mumbai", "toss_winner": "MI",
         "toss_decision": "field", "xi1": xi1, "xi2": xi2, "impact1": im1, "impact2": im2}
    b.update(over)
    return b


def test_teams_lists_ten(client):
    assert len(client.get("/api/teams").json()) == 10


def test_index_served(client):
    assert client.get("/").status_code == 200


def test_predict_happy_path(client):
    r = client.post("/api/predict", json=body(client))
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["team1_prob"] + d["team2_prob"] == pytest.approx(1.0)
    assert d["winner"] in ("CSK", "MI")


def test_same_team_422(client):
    assert client.post("/api/predict", json=body(client, team2="CSK")).status_code == 422


def test_toss_winner_not_playing_422(client):
    assert client.post("/api/predict", json=body(client, toss_winner="RCB")).status_code == 422


def test_xi_wrong_size_422(client):
    b = body(client)
    b["xi1"] = b["xi1"][:10]
    assert client.post("/api/predict", json=b).status_code == 422


def test_player_in_both_xis_422(client):
    b = body(client)
    b["xi2"] = b["xi2"][:10] + [b["xi1"][0]]
    assert client.post("/api/predict", json=b).status_code == 422


def test_impact_in_own_xi_422(client):
    b = body(client)
    b["impact1"] = b["xi1"][0]
    assert client.post("/api/predict", json=b).status_code == 422


def test_unknown_player_422(client):
    b = body(client)
    b["xi1"] = b["xi1"][:10] + ["not-a-player"]
    assert client.post("/api/predict", json=b).status_code == 422


def test_unknown_venue_422(client):
    assert client.post("/api/predict", json=body(client, venue="Lord's")).status_code == 422


def test_debutants_allowed_to_repeat(client):
    b = body(client)
    b["xi1"] = b["xi1"][:9] + ["debutant", "debutant"]
    assert client.post("/api/predict", json=b).status_code == 200


def test_unknown_team_squad_404(client):
    assert client.get("/api/teams/XYZ/squad").status_code == 404


def test_players_search(client):
    assert client.get("/api/players", params={"q": "kohli"}).json()


def test_model_endpoint_matches_file(client):
    assert client.get("/api/model").json() == json.loads((ROOT / "artifacts/metrics.json").read_text())


def test_same_impact_player_for_both_sides_422(client):
    b = body(client)
    b["impact2"] = b["impact1"]
    assert b["impact1"]
    assert client.post("/api/predict", json=b).status_code == 422
