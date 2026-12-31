from __future__ import annotations

import faiss
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from honestfeed.api.app import create_app
from honestfeed.api.recommender import Recommender
from honestfeed.ranking.multitask import MultiTaskRanker, class_probability
from honestfeed.retrieval.two_tower import TwoTower

VIDEOS = 40


@pytest.fixture
def client():
    torch.manual_seed(0)
    tower = TwoTower(3, VIDEOS, embedding_dim=4, hidden_dim=8)
    with torch.inference_mode():
        vectors = tower.encode_videos(torch.arange(VIDEOS), torch.zeros(VIDEOS, 3)).numpy()
    index = faiss.IndexFlatIP(4)
    index.add(vectors)
    state = {
        "user_state": np.array([[25, 10, 25, 20.0], [30, 3, 30, 9.0], [0, 0, 0, 0]]),
        "seen_offsets": np.array([0, 2, 3, 3]),
        "seen_videos": np.array([5, 6, 7]),
        "popular_videos": np.arange(VIDEOS)[::-1],
    }
    catalog = {
        "history": np.ones((VIDEOS, 3), dtype=np.float32),
        "duration_ms": np.full(VIDEOS, 30_000, dtype=np.float32),
    }
    recommender = Recommender(
        tower,
        MultiTaskRanker(3, VIDEOS, embedding_dim=4, shared_dim=8),
        index,
        state,
        catalog,
        {"like": 50.0, "long_view": 2.0},
        retrieval_weight=1.0,
    )
    with TestClient(create_app(recommender)) as test_client:
        yield test_client


def feed_ids(client, user_id, limit=50):
    videos = client.get(f"/api/feed/{user_id}", params={"limit": limit}).json()["videos"]
    return [video["video_id"] for video in videos]


def test_feed_is_sorted_unique_and_skips_seen_videos(client):
    body = client.get("/api/feed/0", params={"limit": 50}).json()
    ids = [video["video_id"] for video in body["videos"]]
    scores = [video["score"] for video in body["videos"]]
    assert body["source"] == "personalized"
    assert len(ids) == len(set(ids)) == VIDEOS - 2
    assert not {5, 6} & set(ids)
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("user_id", [2, 999])
def test_users_without_history_get_popular_videos(client, user_id):
    body = client.get(f"/api/feed/{user_id}", params={"limit": 3}).json()
    assert body["source"] == "popular"
    assert [video["video_id"] for video in body["videos"]] == [39, 38, 37]


def test_a_view_updates_history_and_reset_restores_it(client):
    watched = feed_ids(client, 0, 1)[0]
    event = {"user_id": 0, "video_id": watched, "watch_seconds": 18}
    history = client.post("/api/views", json=event).json()
    assert history["count"] == 26
    assert history["engagement_rate"] == pytest.approx(11 / 26)
    assert history["watch_ratio"] == pytest.approx(20.6 / 26)
    assert watched not in feed_ids(client, 0)
    assert client.delete("/api/sessions/0").status_code == 204
    assert watched in feed_ids(client, 0)


def test_bad_input_is_rejected(client):
    unknown = {"user_id": 0, "video_id": VIDEOS, "watch_seconds": 1}
    assert client.post("/api/views", json=unknown).status_code == 404
    assert client.post("/api/views", json=unknown | {"watch_seconds": -1}).status_code == 422
    assert client.get("/api/feed/0", params={"limit": 0}).status_code == 422


def test_class_probability_removes_the_training_weight():
    assert class_probability(np.log(4.0), 4.0) == pytest.approx(0.5)
