import json
from pathlib import Path

from ipl.ingest import parse_match

FIX = Path(__file__).parent / "fixtures"


def load(match_id):
    raw = json.loads((FIX / f"{match_id}.json").read_text())
    return raw, *parse_match(raw, match_id)


def test_super_over_winner():
    _, m, _ = load("1082625")
    assert m["result"] == "tie"
    assert m["winner"] == "MI"


def test_no_result():
    _, m, _ = load("1178424")
    assert m["result"] == "no_result"
    assert m["winner"] == ""


def test_dl_method():
    _, m, _ = load("1082648")
    assert m["method"] == "D/L"
    assert m["winner"] == "KKR"
    assert m["result"] == "normal"


def test_impact_player_listed():
    _, m, _ = load("1422119")
    assert m["impact1"] != "" or m["impact2"] != ""
    for side in ("1", "2"):
        if m[f"impact{side}"]:
            assert m[f"impact{side}"] in m[f"xi{side}"].split(";")
            assert len(m[f"xi{side}"].split(";")) == 12


def test_season_from_date():
    _, m, _ = load("1216492")  # Cricsheet labels it "2020/21", played 2020-09-19
    assert m["season"] == 2020
    assert m["date"] == "2020-09-19"


def test_batting_totals_match_scorecard():
    raw, m, rows = load("1082625")
    reg = raw["info"]["registry"]["people"]
    for inn in raw["innings"]:
        team_raw = inn["team"]
        if inn.get("super_over"):
            continue
        total = extras = 0
        for over in inn["overs"]:
            for d in over["deliveries"]:
                total += d["runs"]["total"]
                extras += d["runs"]["extras"]
        team_ids = {reg[n] for n in raw["info"]["players"][team_raw]}
        bat_runs = sum(r["runs"] for r in rows if r["player_id"] in team_ids)
        assert bat_runs + extras == total


def test_wides_not_balls_faced():
    raw = {
        "info": {
            "dates": ["2024-04-01"], "season": "2024", "venue": "Eden Gardens, Kolkata", "city": "Kolkata",
            "teams": ["Kolkata Knight Riders", "Mumbai Indians"],
            "toss": {"winner": "Mumbai Indians", "decision": "field"},
            "outcome": {"winner": "Kolkata Knight Riders", "by": {"runs": 1}},
            "players": {"Kolkata Knight Riders": ["Bat A", "Bat B"], "Mumbai Indians": ["Bowl X"]},
            "registry": {"people": {"Bat A": "a1", "Bat B": "b1", "Bowl X": "x1"}},
        },
        "innings": [{
            "team": "Kolkata Knight Riders",
            "overs": [{"over": 0, "deliveries": [
                {"batter": "Bat A", "bowler": "Bowl X", "non_striker": "Bat B",
                 "runs": {"batter": 0, "extras": 1, "total": 1}, "extras": {"wides": 1}},
                {"batter": "Bat A", "bowler": "Bowl X", "non_striker": "Bat B",
                 "runs": {"batter": 0, "extras": 0, "total": 0}},
            ]}],
        }],
    }
    m, rows = parse_match(raw, "t1")
    by_id = {r["player_id"]: r for r in rows}
    assert by_id["a1"]["balls_faced"] == 1
    assert by_id["x1"]["balls_bowled"] == 1
    assert by_id["x1"]["runs_conceded"] == 1
    assert by_id["b1"]["balls_faced"] == 0


def test_team_totals_and_batting_order():
    raw, m, _ = load("1082625")
    first = next(inn for inn in raw["innings"] if not inn.get("super_over"))
    runs = sum(d["runs"]["total"] for o in first["overs"] for d in o["deliveries"])
    assert int(m["runs_bat_first"]) == runs
    from ipl.names import normalise_team
    assert m["bat_first"] == normalise_team(first["team"])
    assert 0 < int(m["balls_bat_first"]) <= 120
    assert 0 <= int(m["wkts_bat_first"]) <= 10


def test_win_margins():
    _, m, _ = load("1082648")
    assert m["win_by_wickets"] == 7 and m["win_by_runs"] == 0
    _, nr, _ = load("1178424")
    assert nr["win_by_wickets"] == 0 and nr["win_by_runs"] == 0
