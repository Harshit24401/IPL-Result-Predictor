"""Chronological, leakage-free feature engine.

THE RULE: walk matches in date order. For each match, first compute its features from
the running state (which only contains earlier matches), and only then update the state
with that match's result. So no feature can contain information from the match itself
or anything after it. `tests/test_features.py::test_no_leakage` checks this directly.

The same FeatureEngine is used for training (replaying history) and for serving
(replaying history, then asking about a hypothetical next match). One code path means
the model sees identically computed features in both places.

Most features are "team1 minus team2" differences. A difference is symmetric by design:
swapping the teams just flips its sign, which makes orientation augmentation trivial.
"""
from __future__ import annotations

import statistics
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ipl.ingest import PROCESSED_DIR
from ipl.names import HOME_VENUES
from ipl.ratings import PlayerRatings

FEATURES: list[str] = [
    "elo_diff",            # team strength from all past results, recent ones weighted more
    "form_diff",           # win rate over the last 5 decided matches
    "season_winpct_diff",  # win rate so far this season
    "h2h_team1_winpct",    # team1's record against this opponent
    "venue_winpct_diff",   # each team's record at this ground
    "is_home_team1",
    "is_home_team2",
    "toss_won_team1",
    "toss_bat",            # did the toss winner choose to bat first
    "venue_chase_winpct",  # how often the chasing side wins at this ground
    "xi_bat_diff",         # batting strength of the players actually on the field
    "xi_bowl_diff",        # bowling strength of the players actually on the field
    "xi_exp_diff",         # IPL experience of the side (median matches played)
    "nrr_diff",            # net run rate over the last 10 matches: HOW MUCH a team wins/loses by
    "xi_bat_recent_diff",  # batting strength using each player's last-10 form
    "xi_bowl_recent_diff", # bowling strength using each player's last-10 form
]

DIFF_FEATURES = [f for f in FEATURES if f.endswith("_diff")]

ELO_START = 1500.0
FORM_WINDOW = 5
PSEUDO_GAMES = 2  # win rates start as if each team had won 1 of 2 games (i.e. 50%)
CHASE_PSEUDO = 5  # venue chase rate starts as 5 games at the league-wide chase rate
TOP_BATTERS = 7  # a T20 side bats roughly 7 deep...
TOP_BOWLERS = 5  # ...and needs 5 bowlers. Fixed counts keep 11- and 12-player sides comparable.
NRR_WINDOW = 10
NRR_PSEUDO_OVERS = 40  # NRR starts as if each team had 2 average matches (40 overs each way)
LEAGUE_RUN_RATE = 8.0  # runs per over used for those pseudo matches; cancels out in the diff
MARGIN_FULL_RUNS = 50  # a win by 50+ runs counts as a maximal margin...
MARGIN_FULL_WKTS = 10  # ...as does a 10-wicket win


@dataclass
class MatchContext:
    team1: str
    team2: str
    venue: str
    season: int
    toss_winner: str
    toss_decision: str  # "bat" | "field"
    xi1: list[str]
    xi2: list[str]


def _rate(wins: float, games: float, prior: float = 0.5, strength: float = PSEUDO_GAMES) -> float:
    """Shrunk win rate. With 0 games it returns the prior, so a first meeting is neutral."""
    return (wins + strength * prior) / (games + strength)


class FeatureEngine:
    def __init__(self, elo_k: float = 24, elo_regress: float = 0.25, elo_mov: float = 0.0) -> None:
        self.elo_k = elo_k
        # Margin of victory: with elo_mov > 0 a thrashing moves ratings more than a
        # last-ball win, because it says more about the gap between the teams.
        self.elo_mov = elo_mov
        # Squads change a lot between seasons (auctions), so each new season every
        # team's Elo is pulled part of the way back towards average.
        self.elo_regress = elo_regress
        self.ratings = PlayerRatings()
        self._elo: dict[str, float] = defaultdict(lambda: ELO_START)
        self._elo_season: dict[str, int] = {}
        self._form: dict[str, deque] = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
        self._season: dict[tuple, list] = defaultdict(lambda: [0, 0])  # (season, team) -> [wins, games]
        self._h2h: dict[tuple, list] = defaultdict(lambda: [0, 0])  # (team, opp) -> [team wins, games]
        self._venue: dict[tuple, list] = defaultdict(lambda: [0, 0])  # (team, venue) -> [wins, games]
        self._chase: dict[str, list] = defaultdict(lambda: [0, 0])  # venue -> [chasing wins, games]
        self._league_chase = [0, 0]
        # team -> last NRR_WINDOW matches of (runs for, overs faced, runs against, overs bowled)
        self._nrr: dict[str, deque] = defaultdict(lambda: deque(maxlen=NRR_WINDOW))

    # ---- Elo ---------------------------------------------------------------
    def _rating(self, team: str, season: int | None) -> float:
        """Current Elo, with the new-season pull towards average applied if this
        team has not played yet in `season`. Read-only: does not change state."""
        r = self._elo[team]
        last = self._elo_season.get(team)
        if season is not None and last is not None and season > last:
            r = ELO_START + (1 - self.elo_regress) * (r - ELO_START)
        return r

    def elo_prob(self, team1: str, team2: str, season: int | None = None) -> float:
        r1, r2 = self._rating(team1, season), self._rating(team2, season)
        return 1.0 / (1.0 + 10 ** ((r2 - r1) / 400))

    # ---- features ----------------------------------------------------------
    def features(self, ctx: MatchContext) -> dict[str, float]:
        t1, t2, v, s = ctx.team1, ctx.team2, ctx.venue, ctx.season
        r = self.ratings

        def form(team: str) -> float:
            res = self._form[team]
            return _rate(sum(res), len(res))

        def top(values, n):
            return sum(sorted(values, reverse=True)[:n])

        def xi(players: list[str]) -> tuple[float, ...]:
            exp = statistics.median(r.matches(p) for p in players) if players else 0.0
            return (top((r.bat(p) for p in players), TOP_BATTERS),
                    top((r.bowl(p) for p in players), TOP_BOWLERS),
                    float(exp),
                    top((r.bat_recent(p) for p in players), TOP_BATTERS),
                    top((r.bowl_recent(p) for p in players), TOP_BOWLERS))

        def nrr(team: str) -> float:
            rf, of, ra, ob = (sum(x[i] for x in self._nrr[team]) for i in range(4))
            pseudo_runs = NRR_PSEUDO_OVERS * LEAGUE_RUN_RATE
            return (rf + pseudo_runs) / (of + NRR_PSEUDO_OVERS) - (ra + pseudo_runs) / (ob + NRR_PSEUDO_OVERS)

        b1, w1, e1, br1, wr1 = xi(ctx.xi1)
        b2, w2, e2, br2, wr2 = xi(ctx.xi2)
        h_w, h_g = self._h2h[(t1, t2)]
        league_chase = _rate(*self._league_chase)
        c_w, c_g = self._chase[v]
        return {
            "elo_diff": self._rating(t1, s) - self._rating(t2, s),
            "form_diff": form(t1) - form(t2),
            "season_winpct_diff": _rate(*self._season[(s, t1)]) - _rate(*self._season[(s, t2)]),
            "h2h_team1_winpct": _rate(h_w, h_g),
            "venue_winpct_diff": _rate(*self._venue[(t1, v)]) - _rate(*self._venue[(t2, v)]),
            "is_home_team1": float(v in HOME_VENUES.get(t1, ())),
            "is_home_team2": float(v in HOME_VENUES.get(t2, ())),
            "toss_won_team1": float(ctx.toss_winner == t1),
            "toss_bat": float(ctx.toss_decision == "bat"),
            "venue_chase_winpct": _rate(c_w, c_g, prior=league_chase, strength=CHASE_PSEUDO),
            "xi_bat_diff": b1 - b2,
            "xi_bowl_diff": w1 - w2,
            "xi_exp_diff": e1 - e2,
            "nrr_diff": nrr(t1) - nrr(t2),
            "xi_bat_recent_diff": br1 - br2,
            "xi_bowl_recent_diff": wr1 - wr2,
        }

    # ---- state update (only AFTER features were taken) ---------------------
    def update(self, match: dict, innings_rows: list[dict]) -> None:
        # Player stats count even in a washed-out match: the balls were really bowled.
        self.ratings.update(innings_rows)
        if match["result"] == "no_result" or not match["winner"]:
            return
        t1, t2, v, s = match["team1"], match["team2"], match["venue"], int(match["season"])
        won1 = 1 if match["winner"] == t1 else 0

        r1, r2 = self._rating(t1, s), self._rating(t2, s)
        expected1 = 1.0 / (1.0 + 10 ** ((r2 - r1) / 400))
        margin = 0.0  # 0 = last-ball finish (or super over), 1 = thrashing
        if match["result"] == "normal":
            margin = max(min(int(match.get("win_by_runs") or 0) / MARGIN_FULL_RUNS, 1.0),
                         min(int(match.get("win_by_wickets") or 0) / MARGIN_FULL_WKTS, 1.0))
        k = self.elo_k * (1 + self.elo_mov * margin)
        self._elo[t1] = r1 + k * (won1 - expected1)
        self._elo[t2] = r2 - k * (won1 - expected1)

        # Net run rate, skipping rain-shortened (D/L) games where the targets are rescaled.
        # As in the official rule, a side bowled out is charged its full 20 overs.
        if not match.get("method") and match.get("bat_first") in (t1, t2):
            def overs(balls, wkts):
                return 20.0 if int(wkts) >= 10 else int(balls) / 6
            bf = match["bat_first"]
            ch = t2 if bf == t1 else t1
            o_bf = overs(match["balls_bat_first"], match["wkts_bat_first"])
            o_ch = overs(match["balls_chase"], match["wkts_chase"])
            if o_bf > 0 and o_ch > 0:
                rbf, rch = int(match["runs_bat_first"]), int(match["runs_chase"])
                self._nrr[bf].append((rbf, o_bf, rch, o_ch))
                self._nrr[ch].append((rch, o_ch, rbf, o_bf))
        self._elo_season[t1] = self._elo_season[t2] = s

        for team, w in ((t1, won1), (t2, 1 - won1)):
            self._form[team].append(w)
            self._season[(s, team)][0] += w
            self._season[(s, team)][1] += 1
            self._venue[(team, v)][0] += w
            self._venue[(team, v)][1] += 1
        self._h2h[(t1, t2)][0] += won1
        self._h2h[(t1, t2)][1] += 1
        self._h2h[(t2, t1)][0] += 1 - won1
        self._h2h[(t2, t1)][1] += 1

        # Chasing record only for matches decided in normal play (a super over is not a chase).
        if match["result"] == "normal":
            toss = match["toss_winner"]
            bat_first = toss if match["toss_decision"] == "bat" else (t2 if toss == t1 else t1)
            chase_won = int(match["winner"] != bat_first)
            self._chase[v][0] += chase_won
            self._chase[v][1] += 1
            self._league_chase[0] += chase_won
            self._league_chase[1] += 1


def context_from_row(m: dict) -> MatchContext:
    return MatchContext(team1=m["team1"], team2=m["team2"], venue=m["venue"], season=int(m["season"]),
                        toss_winner=m["toss_winner"], toss_decision=m["toss_decision"],
                        xi1=str(m["xi1"]).split(";"), xi2=str(m["xi2"]).split(";"))


META_COLUMNS = ["match_id", "season", "date", "team1", "team2", "venue", "toss_winner", "winner", "result"]


def build_feature_table(matches: pd.DataFrame, innings: pd.DataFrame, engine: FeatureEngine) -> pd.DataFrame:
    """One row per match: features from the state BEFORE the match, then the label."""
    by_match = {mid: g.to_dict("records") for mid, g in innings.groupby("match_id", sort=False)}
    rows = []
    for m in matches.to_dict("records"):
        f = engine.features(context_from_row(m))  # 1) features from the past only
        rows.append({**{c: m[c] for c in META_COLUMNS}, **f,
                     "team1_won": float(m["winner"] == m["team1"]) if m["winner"] else np.nan})
        engine.update(m, by_match.get(m["match_id"], []))  # 2) now learn from this match
    return pd.DataFrame(rows, columns=META_COLUMNS + FEATURES + ["team1_won"])


def swap(row: dict) -> dict:
    """The same match seen from the other side. Used to make training orientation-free."""
    out = dict(row)
    for f in DIFF_FEATURES:
        if f in row:
            out[f] = -row[f]
    if "h2h_team1_winpct" in row:
        out["h2h_team1_winpct"] = 1 - row["h2h_team1_winpct"]
    if "is_home_team1" in row:
        out["is_home_team1"], out["is_home_team2"] = row["is_home_team2"], row["is_home_team1"]
    if "toss_won_team1" in row:
        out["toss_won_team1"] = 1 - row["toss_won_team1"]
    if "team1_won" in row:
        out["team1_won"] = 1 - row["team1_won"]
    if "team1" in row:
        out["team1"], out["team2"] = row["team2"], row["team1"]
    return out


def load_processed(processed_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the ingested CSVs. IDs stay strings; empty cells stay "" rather than NaN."""
    matches = pd.read_csv(Path(processed_dir) / "matches.csv", dtype=str, keep_default_na=False)
    matches["season"] = matches["season"].astype(int)
    innings = pd.read_csv(Path(processed_dir) / "player_innings.csv", dtype={"match_id": str, "player_id": str,
                                                                            "team": str})
    return matches, innings
