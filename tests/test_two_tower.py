from __future__ import annotations

import faiss
import numpy as np
import torch

from honestfeed.baselines.models import TARGET
from honestfeed.retrieval.__main__ import (
    ROW_COLUMNS,
    _score_catalog_batch,
    sample_training_rows,
)
from honestfeed.retrieval.two_tower import TwoTower, history_vector


def test_two_tower_embeddings_are_normalized_and_differentiable():
    model = TwoTower(user_count=5, video_count=7, embedding_dim=8, hidden_dim=16)
    users = torch.tensor([1, 2], dtype=torch.long)
    videos = torch.tensor([3, 4], dtype=torch.long)
    user_features = torch.zeros((2, 3), dtype=torch.float32)
    video_features = torch.zeros((2, 3), dtype=torch.float32)

    logits = model(users, videos, user_features, video_features)
    logits.sum().backward()

    user_vectors = model.encode_users(users, user_features)
    video_vectors = model.encode_videos(videos, video_features)
    assert logits.shape == (2,)
    assert torch.allclose(user_vectors.norm(dim=1), torch.ones(2), atol=1e-6)
    assert torch.allclose(video_vectors.norm(dim=1), torch.ones(2), atol=1e-6)
    assert model.user_embedding.weight.grad is not None
    assert model.video_embedding.weight.grad is not None


def test_history_features_are_bounded_and_count_is_log_scaled():
    features = history_vector(9, 0.25, 20)

    assert np.isclose(features[0], np.log1p(9))
    assert features[1] == 0.25
    assert features[2] == 1.0


def test_missing_history_values_map_to_neutral_features():
    features = history_vector(0, None, None)

    assert np.array_equal(features, np.zeros(3, dtype=np.float32))


def test_faiss_search_scores_the_indexed_catalog(spark):
    model = TwoTower(user_count=2, video_count=3, embedding_dim=4, hidden_dim=8)
    vectors = model.encode_videos(
        torch.arange(3), torch.zeros((3, 3), dtype=torch.float32)
    ).detach().numpy().astype(np.float32)
    index = faiss.IndexFlatIP(4)
    index.add(vectors)
    row = spark.createDataFrame(
        [(1, 2, 1, 0.5, 0.25)],
            [
                "user_id", "video_id", "user_history_count",
                "user_history_engagement_rate", "user_history_watch_ratio",
            ],
    ).first()
    hits = {1: 0, 3: 0}
    ndcg = {1: 0.0, 3: 0.0}

    _score_catalog_batch(
        model, [row], index, torch.device("cpu"), (1, 3), hits, ndcg
    )

    assert sum(hits.values()) >= 1
    assert all(0.0 <= score <= 1.0 for score in ndcg.values())


def test_negative_sampling_is_seeded_and_uses_observed_training_rows(spark):
    records = []
    for label in (0, 1):
        for index in range(100):
            row = {
                "user_id": index % 4,
                "video_id": index % 8,
                "time_ms": 1000 + index,
                "date": 20220501,
                "tab": 1,
                "source_log": "standard_late",
                "label_duration_engaged": label,
                "user_history_count": index,
                "user_history_engagement_rate": 0.2,
                "user_history_watch_ratio": 0.4,
                "video_history_count": index,
                "video_history_engagement_rate": 0.3,
                "video_history_watch_ratio": 0.5,
            }
            records.append(tuple(row[column] for column in ROW_COLUMNS))
    frame = spark.createDataFrame(records, schema=list(ROW_COLUMNS))

    first, sampling = sample_training_rows(
        frame, max_positive=30, negative_ratio=2, seed=31
    )
    second, _ = sample_training_rows(
        frame, max_positive=30, negative_ratio=2, seed=31
    )

    assert first.sort_values("time_ms").equals(second.sort_values("time_ms"))
    assert set(first[TARGET].unique()) == {0, 1}
    assert 15 <= sampling["sampled_positive_rows"] <= 45
    assert 30 <= sampling["sampled_negative_rows"] <= 90
    assert set(first["source_log"]) == {"standard_late"}
