"""Two-tower retrieval model and leakage-aware training utilities."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DENSE_FEATURES = 3
DEFAULT_EMBEDDING_DIM = 32
DEFAULT_HIDDEN_DIM = 64


class TwoTower(nn.Module):
    def __init__(
        self,
        user_count: int,
        video_count: int,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
    ) -> None:
        super().__init__()
        self.user_count = user_count
        self.video_count = video_count
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.user_embedding = nn.Embedding(user_count, embedding_dim)
        self.video_embedding = nn.Embedding(video_count, embedding_dim)
        self.user_tower = nn.Sequential(
            nn.Linear(embedding_dim + DENSE_FEATURES, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.video_tower = nn.Sequential(
            nn.Linear(embedding_dim + DENSE_FEATURES, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        nn.init.normal_(self.user_embedding.weight, std=0.05)
        nn.init.normal_(self.video_embedding.weight, std=0.05)

    def encode_users(self, user_ids: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        encoded = self.user_tower(torch.cat((self.user_embedding(user_ids), features), dim=-1))
        return F.normalize(encoded, p=2, dim=-1)

    def encode_videos(self, video_ids: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        encoded = self.video_tower(torch.cat((self.video_embedding(video_ids), features), dim=-1))
        return F.normalize(encoded, p=2, dim=-1)

    def forward(
        self,
        user_ids: torch.Tensor,
        video_ids: torch.Tensor,
        user_features: torch.Tensor,
        video_features: torch.Tensor,
    ) -> torch.Tensor:
        users = self.encode_users(user_ids, user_features)
        videos = self.encode_videos(video_ids, video_features)
        return (users * videos).sum(dim=-1) * 10.0


def _as_float(value: Any) -> float:
    if value is None:
        return 0.0
    return float(value)


def user_feature_array(rows: Iterable[Any]) -> np.ndarray:
    return np.asarray(
        [
            [
                math.log1p(max(_as_float(row["user_history_count"]), 0.0)),
                _as_float(row["user_history_engagement_rate"]),
                min(max(_as_float(row["user_history_watch_ratio"]), 0.0), 10.0) / 10.0,
            ]
            for row in rows
        ],
        dtype=np.float32,
    )


def video_feature_array(rows: Iterable[Any]) -> np.ndarray:
    return np.asarray(
        [
            [
                math.log1p(max(_as_float(row["video_history_count"]), 0.0)),
                _as_float(row["video_history_engagement_rate"]),
                min(max(_as_float(row["video_history_watch_ratio"]), 0.0), 10.0) / 10.0,
            ]
            for row in rows
        ],
        dtype=np.float32,
    )


def history_vector(count: float, engagement_rate: float, watch_ratio: float) -> np.ndarray:
    return np.asarray(
        [
            math.log1p(max(float(count), 0.0)),
            _as_float(engagement_rate),
            min(max(_as_float(watch_ratio), 0.0), 10.0) / 10.0,
        ],
        dtype=np.float32,
    )


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable; use --device cpu or auto")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu or auto")
    return torch.device(requested)
