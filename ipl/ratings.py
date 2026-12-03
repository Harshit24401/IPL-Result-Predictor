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

from collections import defaultdict
from typing import Iterable

K_BALLS = 60  # phantom balls faced for strike-rate shrinkage
K_APP = 5  # phantom appearances for balls-per-appearance shrinkage
K_BOWL = 120  # phantom balls bowled for economy / wicket-rate shrinkage
RUNS_PER_WICKET = 20
DEBUT_DISCOUNT = 0.8  # an unknown debutant is assumed a bit below an average player
DEBUTANT = "debutant"


class PlayerRatings:
    def __init__(self) -> None:
        # player_id -> [appearances, runs, balls_faced, balls_bowled, runs_conceded, wickets]
        self._p: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
        self._league = [0, 0, 0, 0, 0, 0]

    def update(self, rows: Iterable[dict]) -> None:
        for row in rows:
            vals = (1, int(row["runs"]), int(row["balls_faced"]), int(row["balls_bowled"]),
                    int(row["runs_conceded"]), int(row["wickets"]))
            p = self._p[str(row["player_id"])]
            for i, v in enumerate(vals):
                p[i] += v
                self._league[i] += v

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

    def bat(self, player_id: str) -> float:
        if not self._known(player_id):
            return self._league_rpb() * self._league_bpa() * DEBUT_DISCOUNT
        app, runs, balls, *_ = self._p[player_id]
        rpb = (runs + K_BALLS * self._league_rpb()) / (balls + K_BALLS)
        bpa = (balls + K_APP * self._league_bpa()) / (app + K_APP)
        return rpb * bpa

    def bowl(self, player_id: str) -> float:
        if not self._known(player_id):
            return 0.0
        _, _, _, bb, rc, wk = self._p[player_id]
        if bb == 0:  # never bowled: contributes nothing with the ball
            return 0.0
        le, lw = self._league_econ(), self._league_wpb()
        econ = (rc + K_BOWL * le) / (bb + K_BOWL)
        wpb = (wk + K_BOWL * lw) / (bb + K_BOWL)
        return 24 * ((le - econ) + RUNS_PER_WICKET * (wpb - lw))
