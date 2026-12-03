"""Turn Cricsheet match JSON files into three flat CSVs.

matches.csv        one row per match (teams, venue, toss, result, both XIs)
player_innings.csv one row per player per match (batting + bowling totals)
players.csv        player_id -> display name

Everything downstream reads these CSVs, never the raw JSON. They are committed, so the
app runs from a fresh clone without downloading anything.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from ipl.download import RAW_DIR
from ipl.names import normalise_team, normalise_venue

PROCESSED_DIR = Path("data/processed")

MATCH_COLUMNS = ["match_id", "date", "season", "venue", "city", "team1", "team2", "toss_winner",
                 "toss_decision", "winner", "result", "method", "xi1", "xi2", "impact1", "impact2",
                 "win_by_runs", "win_by_wickets", "bat_first",
                 "runs_bat_first", "balls_bat_first", "wkts_bat_first", "runs_chase", "balls_chase", "wkts_chase"]
INNINGS_COLUMNS = ["match_id", "player_id", "team", "runs", "balls_faced", "dismissed",
                   "balls_bowled", "runs_conceded", "wickets"]

# Dismissals the bowler does not get credit for.
NOT_BOWLER_WICKETS = {"run out", "retired hurt", "retired out", "obstructing the field", "retired not out"}
# "Dismissals" that do not end a batter's innings as a failure.
NOT_DISMISSALS = {"retired hurt", "retired not out"}


def parse_match(raw: dict, match_id: str) -> tuple[dict, list[dict]]:
    info = raw["info"]
    reg = info["registry"]["people"]
    raw_t1, raw_t2 = info["teams"]
    t1, t2 = normalise_team(raw_t1), normalise_team(raw_t2)
    date = info["dates"][0]
    outcome = info["outcome"]

    # Result. A tied match is decided by a super over; Cricsheet stores that winner as
    # "eliminator". For prediction purposes the super-over winner won the match.
    if outcome.get("result") == "no result":
        result, winner = "no_result", ""
    elif outcome.get("result") == "tie":
        result, winner = "tie", normalise_team(outcome["eliminator"]) if "eliminator" in outcome else ""
    else:
        result, winner = "normal", normalise_team(outcome["winner"])

    # Everyone who took part, per team (11, or 12 with an Impact Player since 2023).
    names = {raw_t1: list(info["players"][raw_t1]), raw_t2: list(info["players"][raw_t2])}
    impact = {raw_t1: "", raw_t2: ""}

    stats: dict[str, dict] = {}

    def row(name: str, team_raw: str) -> dict:
        pid = reg[name]
        if pid not in stats:
            stats[pid] = {"match_id": match_id, "player_id": pid, "team": normalise_team(team_raw),
                          "runs": 0, "balls_faced": 0, "dismissed": 0,
                          "balls_bowled": 0, "runs_conceded": 0, "wickets": 0}
        return stats[pid]

    for team_raw, plist in names.items():
        for n in plist:
            row(n, team_raw)

    # Team totals per innings (runs incl. extras, legal balls, wickets), in batting order.
    # These feed net run rate and margin-aware Elo.
    totals: list[dict] = []

    for inn in raw.get("innings", []):
        # Super overs decide ties but are not normal cricket; keep them out of player stats.
        if inn.get("super_over"):
            continue
        bat_team = inn["team"]
        tot = {"team": normalise_team(bat_team), "runs": 0, "balls": 0, "wkts": 0}
        totals.append(tot)
        bowl_team = raw_t2 if bat_team == raw_t1 else raw_t1
        for over in inn["overs"]:
            for d in over["deliveries"]:
                for rep in d.get("replacements", {}).get("match", []):
                    if rep.get("reason") == "impact_player":
                        impact[rep["team"]] = reg[rep["in"]]
                    # Any substitute (impact or concussion) took part, so make sure they are listed.
                    if rep["in"] not in names[rep["team"]]:
                        names[rep["team"]].append(rep["in"])
                        row(rep["in"], rep["team"])
                extras = d.get("extras", {})
                is_wide = "wides" in extras
                is_noball = "noballs" in extras
                batter = row(d["batter"], bat_team)
                bowler = row(d["bowler"], bowl_team)
                tot["runs"] += d["runs"]["total"]
                if not (is_wide or is_noball):
                    tot["balls"] += 1
                tot["wkts"] += sum(1 for w in d.get("wickets", []) if w["kind"] not in NOT_DISMISSALS)
                batter["runs"] += d["runs"]["batter"]
                if not is_wide:  # a wide is not a ball the batter faced
                    batter["balls_faced"] += 1
                if not (is_wide or is_noball):  # only legal balls count towards the bowler's overs
                    bowler["balls_bowled"] += 1
                # Byes and leg-byes are the keeper's/fielders' fault, not the bowler's.
                bowler["runs_conceded"] += d["runs"]["batter"] + extras.get("wides", 0) + extras.get("noballs", 0)
                for w in d.get("wickets", []):
                    if w["kind"] not in NOT_DISMISSALS:
                        row(w["player_out"], bat_team)["dismissed"] = 1
                    if w["kind"] not in NOT_BOWLER_WICKETS:
                        bowler["wickets"] += 1

    def ids(team_raw: str) -> str:
        return ";".join(reg[n] for n in names[team_raw])

    match = {
        "match_id": match_id,
        "date": date,
        # Season from the calendar year: Cricsheet labels some seasons "2007/08" or
        # "2020/21", which would otherwise merge or mislabel whole seasons.
        "season": int(date[:4]),
        "venue": normalise_venue(info["venue"]),
        "city": info.get("city", ""),
        "team1": t1,
        "team2": t2,
        "toss_winner": normalise_team(info["toss"]["winner"]),
        "toss_decision": info["toss"]["decision"],
        "winner": winner,
        "result": result,
        "method": outcome.get("method", ""),
        "xi1": ids(raw_t1),
        "xi2": ids(raw_t2),
        "impact1": impact[raw_t1],
        "impact2": impact[raw_t2],
        "win_by_runs": int(outcome.get("by", {}).get("runs", 0)) if result == "normal" else 0,
        "win_by_wickets": int(outcome.get("by", {}).get("wickets", 0)) if result == "normal" else 0,
    }
    first = totals[0] if totals else {"team": "", "runs": 0, "balls": 0, "wkts": 0}
    chase = totals[1] if len(totals) > 1 else {"runs": 0, "balls": 0, "wkts": 0}
    match.update(bat_first=first["team"], runs_bat_first=first["runs"], balls_bat_first=first["balls"],
                 wkts_bat_first=first["wkts"], runs_chase=chase["runs"], balls_chase=chase["balls"],
                 wkts_chase=chase["wkts"])
    return match, list(stats.values())


def build(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> None:
    matches, innings, players = [], [], {}
    for f in sorted(Path(raw_dir).glob("*.json")):
        raw = json.loads(f.read_text())
        m, rows = parse_match(raw, f.stem)
        matches.append(m)
        innings.extend(rows)
        for name, pid in raw["info"]["registry"]["people"].items():
            players.setdefault(pid, name)
    # Date order is the backbone of the leakage rule: features walk matches in this order.
    matches.sort(key=lambda m: (m["date"], m["match_id"]))
    order = {m["match_id"]: i for i, m in enumerate(matches)}
    innings.sort(key=lambda r: (order[r["match_id"]], r["player_id"]))
    used = {r["player_id"] for r in innings}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "matches.csv", MATCH_COLUMNS, matches)
    _write(out_dir / "player_innings.csv", INNINGS_COLUMNS, innings)
    _write(out_dir / "players.csv", ["player_id", "name"],
           [{"player_id": p, "name": players[p]} for p in sorted(used)])


def _write(path: Path, cols: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    build()
    print(f"wrote CSVs to {PROCESSED_DIR}")
