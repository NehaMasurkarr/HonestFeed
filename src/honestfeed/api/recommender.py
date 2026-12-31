"""Retrieve with FAISS, rank with the multi-task model, and track session feedback."""

from __future__ import annotations

from pathlib import Path
from threading import Lock

import faiss
import numpy as np
import torch

from honestfeed.ranking.multitask import (
    MultiTaskRanker,
    blend_scores,
    class_probability,
    context_id_array,
    dense_feature_array,
    predicted_watch_seconds,
)
from honestfeed.retrieval.two_tower import TwoTower, history_vector

LONG_VIEW_SECONDS = 18.0


class Recommender:
    def __init__(
        self,
        retriever: TwoTower,
        ranker: MultiTaskRanker,
        index: faiss.Index,
        state: dict[str, np.ndarray],
        catalog: dict[str, np.ndarray],
        positive_weights: dict[str, float],
        retrieval_weight: float,
    ) -> None:
        self.retriever = retriever.eval()
        self.ranker = ranker.eval()
        self.index = index
        self.state = state
        self.catalog = catalog
        self.positive_weights = positive_weights
        self.retrieval_weight = retrieval_weight
        self.user_count = len(state["user_state"])
        self.video_count = index.ntotal
        self.sessions: dict[int, tuple[np.ndarray, set[int]]] = {}
        self.lock = Lock()

    @classmethod
    def load(cls, artifacts: Path) -> Recommender:
        ranking = artifacts / "ranking"
        tower = torch.load(ranking / "retriever.pt", map_location="cpu", weights_only=True)
        retriever = TwoTower(
            tower["user_count"], tower["video_count"], tower["embedding_dim"], tower["hidden_dim"]
        )
        retriever.load_state_dict(tower["model_state_dict"])
        saved = torch.load(ranking / "ranker.pt", map_location="cpu", weights_only=True)
        ranker = MultiTaskRanker(
            saved["user_count"], saved["video_count"], saved["embedding_dim"], saved["shared_dim"]
        )
        ranker.load_state_dict(saved["model_state_dict"])
        with np.load(artifacts / "serving" / "state.npz") as state:
            arrays = dict(state)
        return cls(
            retriever,
            ranker,
            faiss.read_index(str(ranking / "videos.faiss")),
            arrays,
            {name: value.numpy() for name, value in saved["catalog_features"].items()},
            saved["positive_weights"],
            saved["retrieval_weight"],
        )

    def knows(self, user_id: int) -> bool:
        return 0 <= user_id < self.user_count and self.state["user_state"][user_id, 0] > 0

    def _session(self, user_id: int) -> tuple[np.ndarray, set[int]]:
        if user_id in self.sessions:
            return self.sessions[user_id]
        if not self.knows(user_id):
            return np.zeros(4), set()
        start, end = self.state["seen_offsets"][user_id : user_id + 2]
        return (
            self.state["user_state"][user_id].copy(),
            set(self.state["seen_videos"][start:end].tolist()),
        )

    def history(self, user_id: int) -> dict[str, float]:
        events, engaged, ratio_events, ratio_sum = self._session(user_id)[0]
        return {
            "count": float(events),
            "engagement_rate": float(engaged / events) if events else 0.0,
            "watch_ratio": float(ratio_sum / ratio_events) if ratio_events else 0.0,
        }

    def record(self, user_id: int, video_id: int, watch_seconds: float) -> dict[str, float]:
        """Add one view to the in-memory session so the next feed reflects it."""
        duration = float(self.catalog["duration_ms"][video_id]) / 1000.0
        engaged = watch_seconds >= min(duration, LONG_VIEW_SECONDS)
        with self.lock:
            totals, seen = self._session(user_id)
            totals = totals + np.array([1.0, engaged, 1.0, watch_seconds / max(duration, 0.001)])
            self.sessions[user_id] = (totals, seen | {video_id})
        return self.history(user_id)

    def reset(self, user_id: int) -> None:
        with self.lock:
            self.sessions.pop(user_id, None)

    @torch.inference_mode()
    def recommend(
        self, user_id: int, limit: int, *, tab: int = 1, hour: int = 20, candidates: int = 100
    ) -> tuple[str, list[dict[str, float]]]:
        seen = self._session(user_id)[1]
        if not self.knows(user_id):
            popular = [int(v) for v in self.state["popular_videos"] if int(v) not in seen]
            return "popular", [self._video(v) for v in popular[:limit]]

        history = self.history(user_id)
        query = self.retriever.encode_users(
            torch.tensor([user_id]), torch.from_numpy(history_vector(*history.values()))[None]
        ).numpy()
        similarity, found = self.index.search(query, self.video_count)
        keep = np.flatnonzero(~np.isin(found[0], list(seen)))[:candidates]
        videos, similarity = found[0][keep], similarity[0][keep]
        if not len(videos):
            return "personalized", []

        size = len(videos)
        item_history = self.catalog["history"][videos]
        rows = {
            "user_history_count": np.full(size, history["count"]),
            "user_history_engagement_rate": np.full(size, history["engagement_rate"]),
            "user_history_watch_ratio": np.full(size, history["watch_ratio"]),
            "video_history_count": item_history[:, 0],
            "video_history_engagement_rate": item_history[:, 1],
            "video_history_watch_ratio": item_history[:, 2],
            "duration_ms": self.catalog["duration_ms"][videos],
            "tab": np.full(size, tab),
            "event_hour": np.full(size, hour),
        }
        output = self.ranker(
            torch.full((size,), user_id),
            torch.from_numpy(videos),
            torch.from_numpy(dense_feature_array(rows)),
            torch.from_numpy(context_id_array(rows)),
        )
        output = {name: value.numpy() for name, value in output.items()}
        score = blend_scores(output["long_view_logit"], similarity, self.retrieval_weight)
        watch = predicted_watch_seconds(output["watch_log_ratio"], rows["duration_ms"])
        like = class_probability(output["like_logit"], self.positive_weights["like"])
        long_view = class_probability(output["long_view_logit"], self.positive_weights["long_view"])
        return "personalized", [
            self._video(int(videos[i]))
            | {
                "score": float(score[i]),
                "predicted_watch_seconds": float(watch[i]),
                "like_probability": float(like[i]),
                "long_view_probability": float(long_view[i]),
            }
            for i in np.argsort(-score, kind="stable")[:limit]
        ]

    def _video(self, video_id: int) -> dict[str, float]:
        return {
            "video_id": video_id,
            "duration_seconds": float(self.catalog["duration_ms"][video_id]) / 1000.0,
        }
