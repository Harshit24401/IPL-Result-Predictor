"""Running player ratings built only from matches already seen.

The problem with raw averages: a player with one 18-off-3-balls cameo has a strike rate
of 600 and would look like the best batter in history. The fix is *empirical-Bayes
shrinkage*: pretend every player starts with K "phantom" balls at the league-average
rate. A player with 3 real balls is still almost exactly league average; a player with
2,000 real balls is almost exactly their own rate. Formally the shrunk rate is

    (player_total + K * league_rate) / (player_count + K)

which is the posterior mean of the player's true rate under a prior centred on the
league rate whose strength is K observations.

Batting rating  = expected runs this player adds per appearance
                = shrunk runs-per-ball  x  shrunk balls-faced-per-appearance.
  (Per *appearance*, not per innings batted, so a No. 11 who rarely bats gets a low
  rating instead of being shrunk up to the league average.)

Bowling rating  = expected runs saved in a full 4-over (24-ball) spell vs an average bowler
                = 24 x [(league economy - shrunk economy) + RUNS_PER_WICKET x (shrunk wkts/ball - league wkts/ball)]
  A wicket is valued at about 20 runs, a common rule of thumb in T20 analytics.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Iterable

K_BALLS = 60  # phantom balls faced for strike-rate shrinkage
K_APP = 5  # phantom appearances for balls-per-appearance shrinkage
K_BOWL = 120  # phantom balls bowled for economy / wicket-rate shrinkage
RUNS_PER_WICKET = 20
DEBUT_DISCOUNT = 0.8  # an unknown debutant is assumed a bit below an average player
DEBUTANT = "debutant"
RECENT_APPS = 10  # "recent form" window, in appearances
K_RECENT_BALLS = 40  # recent rates are shrunk toward the player's own career rate, not the league


class PlayerRatings:
    def __init__(self) -> None:
        # player_id -> [appearances, runs, balls_faced, balls_bowled, runs_conceded, wickets]
        self._p: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
        self._league = [0, 0, 0, 0, 0, 0]
        self._recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=RECENT_APPS))

    def update(self, rows: Iterable[dict]) -> None:
        for row in rows:
            vals = (1, int(row["runs"]), int(row["balls_faced"]), int(row["balls_bowled"]),
                    int(row["runs_conceded"]), int(row["wickets"]))
            pid = str(row["player_id"])
            p = self._p[pid]
            for i, v in enumerate(vals):
                p[i] += v
                self._league[i] += v
            self._recent[pid].append(vals)

    # League averages, with sensible T20 defaults before any data exists.
    def _league_rpb(self) -> float:
        app, runs, balls, *_ = self._league
        return runs / balls if balls else 1.25

    def _league_bpa(self) -> float:
        app, _, balls, *_ = self._league
        return balls / app if app else 10.0

    def _league_econ(self) -> float:
        _, _, _, bb, rc, _ = self._league
        return rc / bb if bb else 1.33

    def _league_wpb(self) -> float:
        _, _, _, bb, _, wk = self._league
        return wk / bb if bb else 0.05

    def _known(self, pid: str) -> bool:
        return pid != DEBUTANT and pid in self._p

    def matches(self, player_id: str) -> int:
        return self._p[player_id][0] if self._known(player_id) else 0

    # Career rates, shrunk toward the league.
    def _career_bat(self, pid: str) -> tuple[float, float]:
        app, runs, balls, *_ = self._p[pid]
        rpb = (runs + K_BALLS * self._league_rpb()) / (balls + K_BALLS)
        bpa = (balls + K_APP * self._league_bpa()) / (app + K_APP)
        return rpb, bpa

    def _career_bowl(self, pid: str) -> tuple[float, float]:
        _, _, _, bb, rc, wk = self._p[pid]
        econ = (rc + K_BOWL * self._league_econ()) / (bb + K_BOWL)
        wpb = (wk + K_BOWL * self._league_wpb()) / (bb + K_BOWL)
        return econ, wpb

    def _bowl_value(self, econ: float, wpb: float) -> float:
        return 24 * ((self._league_econ() - econ) + RUNS_PER_WICKET * (wpb - self._league_wpb()))

    def bat(self, player_id: str) -> float:
        if not self._known(player_id):
            return self._league_rpb() * self._league_bpa() * DEBUT_DISCOUNT
        rpb, bpa = self._career_bat(player_id)
        return rpb * bpa

    def bowl(self, player_id: str) -> float:
        if not self._known(player_id) or self._p[player_id][3] == 0:
            return 0.0  # unknown, or never bowled: contributes nothing with the ball
        return self._bowl_value(*self._career_bowl(player_id))

    # Recent form: the last RECENT_APPS appearances, shrunk toward the player's OWN career
    # rate. A long-standing player in a hot streak moves up; a 3-game streak barely moves.
    def bat_recent(self, player_id: str) -> float:
        if not self._known(player_id):
            return self.bat(player_id)
        rpb_c, bpa_c = self._career_bat(player_id)
        rec = self._recent[player_id]
        runs = sum(v[1] for v in rec)
        balls = sum(v[2] for v in rec)
        rpb = (runs + K_RECENT_BALLS * rpb_c) / (balls + K_RECENT_BALLS)
        bpa = (balls + K_APP * bpa_c) / (len(rec) + K_APP)
        return rpb * bpa

    def bowl_recent(self, player_id: str) -> float:
        if not self._known(player_id) or self._p[player_id][3] == 0:
            return 0.0
        econ_c, wpb_c = self._career_bowl(player_id)
        rec = self._recent[player_id]
        bb = sum(v[3] for v in rec)
        rc = sum(v[4] for v in rec)
        wk = sum(v[5] for v in rec)
        econ = (rc + K_RECENT_BALLS * econ_c) / (bb + K_RECENT_BALLS)
        wpb = (wk + K_RECENT_BALLS * wpb_c) / (bb + K_RECENT_BALLS)
        return self._bowl_value(econ, wpb)
