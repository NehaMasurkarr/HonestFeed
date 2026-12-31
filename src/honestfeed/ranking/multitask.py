"""Shared-representation multi-task ranking network."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

RANKING_DENSE_FEATURES = 7
TAB_COUNT = 15
HOUR_COUNT = 24
DURATION_BUCKETS = 24
DEFAULT_RANKING_EMBEDDING_DIM = 32
DEFAULT_SHARED_DIM = 128


class MultiTaskRanker(nn.Module):
    def __init__(
        self,
        user_count: int,
        video_count: int,
        embedding_dim: int = DEFAULT_RANKING_EMBEDDING_DIM,
        shared_dim: int = DEFAULT_SHARED_DIM,
    ) -> None:
        super().__init__()
        self.user_count = user_count
        self.video_count = video_count
        self.embedding_dim = embedding_dim
        self.shared_dim = shared_dim
        self.user_embedding = nn.Embedding(user_count, embedding_dim)
        self.video_embedding = nn.Embedding(video_count, embedding_dim)
        self.tab_embedding = nn.Embedding(TAB_COUNT, 8)
        self.hour_embedding = nn.Embedding(HOUR_COUNT, 4)
        self.duration_embedding = nn.Embedding(DURATION_BUCKETS, 8)
        self.dense_norm = nn.BatchNorm1d(RANKING_DENSE_FEATURES)
        self.shared = nn.Sequential(
            nn.Linear(embedding_dim * 2 + RANKING_DENSE_FEATURES + 20, shared_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(shared_dim, shared_dim // 2),
            nn.ReLU(),
        )
        self.watch_time_head = nn.Linear(shared_dim // 2, 1)
        self.like_head = nn.Linear(shared_dim // 2, 1)
        self.long_view_head = nn.Linear(shared_dim // 2, 1)
        for table in (
            self.user_embedding,
            self.video_embedding,
            self.tab_embedding,
            self.hour_embedding,
            self.duration_embedding,
        ):
            nn.init.normal_(table.weight, std=0.02)

    def forward(
        self,
        user_ids: torch.Tensor,
        video_ids: torch.Tensor,
        dense_features: torch.Tensor,
        context_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        representation = self.shared(
            torch.cat(
                (
                    self.user_embedding(user_ids),
                    self.video_embedding(video_ids),
                    self.dense_norm(dense_features),
                    self.tab_embedding(context_ids[:, 0]),
                    self.hour_embedding(context_ids[:, 1]),
                    self.duration_embedding(context_ids[:, 2]),
                ),
                dim=-1,
            )
        )
        return {
            "watch_log_ratio": self.watch_time_head(representation).squeeze(-1),
            "like_logit": self.like_head(representation).squeeze(-1),
            "long_view_logit": self.long_view_head(representation).squeeze(-1),
        }


def dense_feature_array(rows: Any) -> np.ndarray:
    user_count = np.maximum(np.asarray(rows["user_history_count"], dtype=np.float32), 0.0)
    user_engagement = np.nan_to_num(
        np.asarray(rows["user_history_engagement_rate"], dtype=np.float32)
    )
    user_watch = (
        np.clip(
            np.nan_to_num(np.asarray(rows["user_history_watch_ratio"], dtype=np.float32)),
            0.0,
            10.0,
        )
        / 10.0
    )
    video_count = np.maximum(np.asarray(rows["video_history_count"], dtype=np.float32), 0.0)
    video_engagement = np.nan_to_num(
        np.asarray(rows["video_history_engagement_rate"], dtype=np.float32)
    )
    video_watch = (
        np.clip(
            np.nan_to_num(np.asarray(rows["video_history_watch_ratio"], dtype=np.float32)),
            0.0,
            10.0,
        )
        / 10.0
    )
    duration = np.maximum(np.asarray(rows["duration_ms"], dtype=np.float32), 0.0) / 1000.0
    return np.column_stack(
        (
            np.log1p(user_count),
            user_engagement,
            user_watch,
            np.log1p(video_count),
            video_engagement,
            video_watch,
            np.log1p(duration),
        )
    ).astype(np.float32, copy=False)


def context_id_array(rows: Any) -> np.ndarray:
    """Tab, hour and duration bucket (two buckets per doubling of duration)."""
    duration = np.maximum(np.asarray(rows["duration_ms"], dtype=np.float32), 0.0) / 1000.0
    bucket = np.minimum(np.log2(duration + 1.0) * 2.0, DURATION_BUCKETS - 1)
    tab = np.clip(np.asarray(rows["tab"], dtype=np.int64), 0, TAB_COUNT - 1)
    hour = np.clip(np.asarray(rows["event_hour"], dtype=np.int64), 0, HOUR_COUNT - 1)
    return np.column_stack((tab, hour, bucket.astype(np.int64)))


def duration_aware_watch_target(
    play_time_ms: np.ndarray,
    duration_ms: np.ndarray,
    *,
    max_ratio: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    duration_seconds = np.asarray(duration_ms, dtype=np.float32) / 1000.0
    play_seconds = np.asarray(play_time_ms, dtype=np.float32) / 1000.0
    valid = duration_seconds > 0
    ratio = np.zeros_like(duration_seconds)
    ratio[valid] = np.minimum(
        np.maximum(play_seconds[valid] / duration_seconds[valid], 0.0), max_ratio
    )
    return np.log1p(ratio), valid


def predicted_watch_seconds(
    watch_log_ratio: np.ndarray,
    duration_ms: np.ndarray,
    *,
    max_ratio: float = 3.0,
) -> np.ndarray:
    ratio = np.clip(np.expm1(np.asarray(watch_log_ratio)), 0.0, max_ratio)
    return ratio * np.asarray(duration_ms, dtype=np.float32) / 1000.0


def blend_scores(
    long_view_logit: np.ndarray, similarity: np.ndarray, retrieval_weight: float
) -> np.ndarray:
    """Combine P(long view | shown) with how well the video matches the user."""
    return long_view_logit + retrieval_weight * 10.0 * similarity


def class_probability(logit: np.ndarray, positive_weight: float) -> np.ndarray:
    """Undo the class weight used in training, then apply the sigmoid."""
    return 1.0 / (1.0 + np.exp(-(np.asarray(logit) - np.log(positive_weight))))
