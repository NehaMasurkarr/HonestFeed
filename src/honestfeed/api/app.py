"""FastAPI service for the feed."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from honestfeed.api.recommender import Recommender


class View(BaseModel):
    user_id: int = Field(ge=0)
    video_id: int = Field(ge=0)
    watch_seconds: float = Field(ge=0, le=3600)


class Video(BaseModel):
    video_id: int
    duration_seconds: float
    score: float | None = None
    predicted_watch_seconds: float | None = None
    like_probability: float | None = None
    long_view_probability: float | None = None


class Feed(BaseModel):
    user_id: int
    source: str
    videos: list[Video]


def create_app(recommender: Recommender | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        artifacts = Path(os.environ.get("HONESTFEED_ARTIFACTS", "artifacts"))
        app.state.recommender = recommender or Recommender.load(artifacts)
        yield

    app = FastAPI(title="HonestFeed", lifespan=lifespan)

    @app.get("/api/health")
    def health() -> dict[str, int | str]:
        model = app.state.recommender
        return {"status": "ok", "users": model.user_count, "videos": model.video_count}

    @app.get("/api/users")
    def users(limit: int = Query(12, ge=1, le=100)) -> list[int]:
        """A repeatable sample of users with at least 20 past views."""
        active = np.flatnonzero(app.state.recommender.state["user_state"][:, 0] >= 20)
        rng = np.random.default_rng(42)
        return sorted(rng.choice(active, min(limit, len(active)), replace=False).tolist())

    @app.get("/api/feed/{user_id}")
    def feed(
        user_id: int,
        limit: int = Query(10, ge=1, le=50),
        tab: int = Query(1, ge=0, le=14),
        hour: int = Query(20, ge=0, le=23),
    ) -> Feed:
        source, videos = app.state.recommender.recommend(user_id, limit, tab=tab, hour=hour)
        return Feed(user_id=user_id, source=source, videos=videos)

    @app.post("/api/views")
    def view(event: View) -> dict[str, float]:
        if event.video_id >= app.state.recommender.video_count:
            raise HTTPException(404, "Unknown video")
        return app.state.recommender.record(event.user_id, event.video_id, event.watch_seconds)

    @app.delete("/api/sessions/{user_id}", status_code=204)
    def reset(user_id: int) -> None:
        app.state.recommender.reset(user_id)

    frontend = Path(os.environ.get("HONESTFEED_FRONTEND", "frontend"))
    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    return app


app = create_app()
