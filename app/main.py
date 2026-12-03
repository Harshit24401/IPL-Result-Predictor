"""FastAPI app: a thin JSON layer over ipl.predict.Predictor, plus the static web UI.

Run:  uvicorn app.main:app --reload     then open http://127.0.0.1:8000
API docs (Swagger) are generated automatically at /docs.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from ipl.features import MatchContext
from ipl.names import ACTIVE_TEAMS
from ipl.predict import ROOT, Predictor
from ipl.ratings import DEBUTANT

WEB = ROOT / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loading replays all of IPL history once (a couple of seconds), so do it at startup,
    # not per request.
    app.state.predictor = Predictor.load()
    yield


app = FastAPI(title="IPL Result Predictor", lifespan=lifespan)


class PredictRequest(BaseModel):
    team1: str = Field(examples=["CSK"])
    team2: str = Field(examples=["MI"])
    venue: str
    toss_winner: str
    toss_decision: Literal["bat", "field"]
    xi1: list[str] = Field(description="11 player IDs, or 'debutant' for an uncapped player")
    xi2: list[str]
    impact1: str | None = Field(default=None, description="Optional Impact Player for team1")
    impact2: str | None = None

    @model_validator(mode="after")
    def check_structure(self):
        """Rules that need no data. Pydantic turns a ValueError here into a 422 response."""
        if self.team1 == self.team2:
            raise ValueError("team1 and team2 must be different")
        for t in (self.team1, self.team2):
            if t not in ACTIVE_TEAMS:
                raise ValueError(f"unknown team {t!r}")
        if self.toss_winner not in (self.team1, self.team2):
            raise ValueError("toss_winner must be one of the two teams")
        for side, xi in (("xi1", self.xi1), ("xi2", self.xi2)):
            if len(xi) != 11:
                raise ValueError(f"{side} must have exactly 11 players, got {len(xi)}")
        for imp, xi, other in ((self.impact1, self.xi1, self.xi2), (self.impact2, self.xi2, self.xi1)):
            if imp and imp != DEBUTANT and (imp in xi or imp in other):
                raise ValueError("an Impact Player cannot already be in an XI")
        # Everyone taking part, Impact Players included: a real player can appear only once.
        named = [p for p in self.xi1 + self.xi2 + [self.impact1, self.impact2] if p and p != DEBUTANT]
        if len(named) != len(set(named)):
            raise ValueError("a player appears twice (within or across the sides)")
        return self


def predictor(request: Request) -> Predictor:
    return request.app.state.predictor


@app.get("/api/teams")
def teams(request: Request):
    return predictor(request).teams()


@app.get("/api/venues")
def venues(request: Request):
    return predictor(request).venues()


@app.get("/api/teams/{team}/squad")
def squad(team: str, request: Request):
    if team not in ACTIVE_TEAMS:
        raise HTTPException(404, f"unknown team {team!r}")
    return predictor(request).squad(team)


@app.get("/api/players")
def players(request: Request, q: str = ""):
    return predictor(request).search_players(q)


@app.get("/api/model")
def model_info(request: Request):
    return predictor(request).metrics()


@app.post("/api/predict")
def predict(req: PredictRequest, request: Request):
    pr = predictor(request)
    # Rules that need the data live here, still answered as 422 (invalid input).
    if req.venue not in pr.venues():
        raise HTTPException(422, f"unknown venue {req.venue!r}")
    every = req.xi1 + req.xi2 + [p for p in (req.impact1, req.impact2) if p]
    unknown = [p for p in every if not pr.known_player(p)]
    if unknown:
        raise HTTPException(422, f"unknown player id(s): {', '.join(unknown)}")
    # An Impact Player takes part in the match, so they count towards their side's strength.
    xi1 = req.xi1 + ([req.impact1] if req.impact1 else [])
    xi2 = req.xi2 + ([req.impact2] if req.impact2 else [])
    ctx = MatchContext(team1=req.team1, team2=req.team2, venue=req.venue, season=pr.season,
                       toss_winner=req.toss_winner, toss_decision=req.toss_decision, xi1=xi1, xi2=xi2)
    out = pr.predict(ctx)
    out["players"] = {p: pr.name(p) for p in xi1 + xi2}
    return out


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
