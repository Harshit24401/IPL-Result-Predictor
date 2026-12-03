"""Serving logic: everything the API needs, with no web code in it.

On load, the predictor replays the full match history through the SAME FeatureEngine
used in training. That rebuilds the latest state (Elo, form, player ratings, venue
records), and a prediction is just "features for a hypothetical next match from that
state" fed to the saved model. Same code path as training, so no train/serve mismatch.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import joblib
import pandas as pd

from ipl.features import FeatureEngine, MatchContext, build_feature_table, load_processed, swap
from ipl.names import ACTIVE_TEAMS, TEAM_NAMES
from ipl.ratings import DEBUTANT

ROOT = Path(__file__).resolve().parent.parent
VENUES_SINCE = 2022  # offer grounds used in recent seasons only
SEASON_OVER_AFTER_DAYS = 30  # no IPL match for a month = that season has finished


def serving_season(matches: pd.DataFrame, today: datetime.date | None = None) -> int:
    """Which season a prediction is "for".

    Mid-season, it is the current season, so this year's record counts. Once the last
    season in the data is over, the next real match opens a NEW season. Training saw
    every season opener with a zero season record and Elo pulled back toward average,
    so serving must present the same situation rather than last year's full record.
    """
    today = today or datetime.date.today()
    last_date = datetime.date.fromisoformat(str(matches.date.max()))
    last_season = int(matches.season.max())
    if (today - last_date).days > SEASON_OVER_AFTER_DAYS:
        return max(last_season + 1, today.year)
    return last_season


class Predictor:
    def __init__(self, model, metadata: dict, metrics: dict, engine: FeatureEngine,
                 matches: pd.DataFrame, innings: pd.DataFrame, names: dict[str, str],
                 today: datetime.date | None = None) -> None:
        self.model = model
        self.metadata = metadata
        self._metrics = metrics
        self.engine = engine
        self.features: list[str] = metadata["features"]
        self.season: int = serving_season(matches, today)
        self._matches = matches
        self._innings = innings
        self._names = names

    @classmethod
    def load(cls, artifacts_dir: Path = ROOT / "artifacts",
             processed_dir: Path = ROOT / "data" / "processed", today: datetime.date | None = None) -> "Predictor":
        metadata = json.loads((Path(artifacts_dir) / "metadata.json").read_text())
        metrics = json.loads((Path(artifacts_dir) / "metrics.json").read_text())
        model = joblib.load(Path(artifacts_dir) / "model.joblib")
        matches, innings = load_processed(processed_dir)
        engine = FeatureEngine(metadata["elo_k"], metadata["elo_regress"], metadata.get("elo_mov", 0.0))
        build_feature_table(matches, innings, engine)  # replay history -> engine holds the latest state
        players = pd.read_csv(Path(processed_dir) / "players.csv", dtype=str)
        return cls(model, metadata, metrics, engine, matches, innings,
                   dict(zip(players.player_id, players.name)), today)

    # ---- lookups for the UI ------------------------------------------------
    def teams(self) -> list[dict]:
        return [{"code": c, "name": TEAM_NAMES[c]} for c in ACTIVE_TEAMS]

    def venues(self) -> list[str]:
        return sorted(self._matches[self._matches.season >= VENUES_SINCE].venue.unique())

    def name(self, pid: str) -> str:
        return "Uncapped debutant" if pid == DEBUTANT else self._names.get(pid, pid)

    def known_player(self, pid: str) -> bool:
        return pid == DEBUTANT or pid in self._names

    def squad(self, team: str) -> list[dict]:
        """Players used by `team` in the latest season; the XI (and Impact Player) from
        its most recent match are flagged so the UI can pre-fill them."""
        m = self._matches
        played = m[(m.team1 == team) | (m.team2 == team)]
        if played.empty:
            return []
        last = played.iloc[-1]
        side = "1" if last.team1 == team else "2"
        last_xi = [p for p in str(last[f"xi{side}"]).split(";") if p]
        impact = str(last[f"impact{side}"])
        season_ids = set(m[m.season == m.season.max()].match_id)
        inn = self._innings
        ids = inn[(inn.team == team) & inn.match_id.isin(season_ids)].player_id.unique().tolist()
        ids = list(dict.fromkeys(last_xi + ids))  # last XI first, keep order, no duplicates
        r = self.engine.ratings
        return [{"player_id": p, "name": self.name(p), "in_last_xi": p in last_xi,
                 "is_last_impact": p == impact, "matches": r.matches(p)} for p in ids]

    def search_players(self, q: str, limit: int = 20) -> list[dict]:
        q = q.strip().lower()
        if not q:
            return []
        hits = [(pid, n) for pid, n in self._names.items() if q in n.lower()]
        r = self.engine.ratings
        hits.sort(key=lambda h: -r.matches(h[0]))  # most experienced first
        return [{"player_id": p, "name": n, "matches": r.matches(p)} for p, n in hits[:limit]]

    def metrics(self) -> dict:
        return self._metrics

    # ---- prediction ----------------------------------------------------------
    def predict(self, ctx: MatchContext) -> dict:
        f = self.engine.features(ctx)
        row = pd.DataFrame([{k: f[k] for k in self.features}])
        sw = pd.DataFrame([swap(row.iloc[0].to_dict())])[self.features]
        # Average both orientations so the answer cannot depend on which team is "team1".
        p1 = float((self.model.predict_proba(row)[0, 1] + 1 - self.model.predict_proba(sw)[0, 1]) / 2)
        return {"winner": ctx.team1 if p1 >= 0.5 else ctx.team2, "team1_prob": p1, "team2_prob": 1 - p1,
                "features": {k: float(f[k]) for k in self.features}}
