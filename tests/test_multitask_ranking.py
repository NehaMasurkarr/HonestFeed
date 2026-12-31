from __future__ import annotations

import faiss
import numpy as np
import pandas as pd
import torch

from honestfeed.ranking.multitask import (
    MultiTaskRanker,
    dense_feature_array,
    duration_aware_watch_target,
    predicted_watch_seconds,
)
from honestfeed.ranking.training import _epoch_loss, rerank_faiss_positive_queries
from honestfeed.retrieval.two_tower import TwoTower


def test_shared_trunk_produces_three_differentiable_task_heads():
    model = MultiTaskRanker(user_count=5, video_count=7, embedding_dim=8, shared_dim=16)
    predictions = model(
        torch.tensor([1, 2]),
        torch.tensor([3, 4]),
        torch.zeros((2, 7), dtype=torch.float32),
        torch.zeros((2, 3), dtype=torch.long),
    )
    sum(value.sum() for value in predictions.values()).backward()

    assert set(predictions) == {"watch_log_ratio", "like_logit", "long_view_logit"}
    assert all(value.shape == (2,) for value in predictions.values())
    assert model.user_embedding.weight.grad is not None
    assert model.video_embedding.weight.grad is not None
    assert model.watch_time_head.weight.grad is not None
    assert model.like_head.weight.grad is not None
    assert model.long_view_head.weight.grad is not None


def test_watch_target_is_duration_normalized_capped_and_masks_zero_duration():
    target, mask = duration_aware_watch_target(
        np.asarray([5000, 50000, 9000]), np.asarray([10000, 10000, 0])
    )
    predicted = predicted_watch_seconds(
        np.asarray([np.log1p(0.5), np.log1p(3.0)]),
        np.asarray([10000, 10000]),
    )

    assert np.allclose(target[:2], [np.log1p(0.5), np.log1p(3.0)])
    assert mask.tolist() == [True, True, False]
    assert np.allclose(predicted, [5.0, 30.0])


def test_dense_rank_features_exclude_same_row_outcomes():
    features = {
        "user_history_count": [4],
        "user_history_engagement_rate": [0.25],
        "user_history_watch_ratio": [0.5],
        "video_history_count": [8],
        "video_history_engagement_rate": [0.75],
        "video_history_watch_ratio": [1.0],
        "duration_ms": [12000],
        "tab": [1],
        "event_hour": [12],
        "label_is_like": [1],
        "label_duration_engaged": [1],
        "label_watch_time_ms": [12000],
    }

    matrix = dense_feature_array(pd.DataFrame(features))
    changed_outcomes = dict(features)
    changed_outcomes.update(label_is_like=[0], label_duration_engaged=[0], label_watch_time_ms=[1])

    assert matrix.shape == (1, 7)
    assert np.array_equal(matrix, dense_feature_array(pd.DataFrame(changed_outcomes)))


def test_multi_task_loss_masks_zero_duration_and_trains_each_head():
    predictions = {
        "watch_log_ratio": torch.tensor([1.0, 0.5], requires_grad=True),
        "like_logit": torch.tensor([0.0, 0.0], requires_grad=True),
        "long_view_logit": torch.tensor([0.0, 0.0], requires_grad=True),
    }
    batch = {
        "watch_mask": torch.tensor([True, False]),
        "watch": torch.tensor([0.5, 0.0]),
        "like": torch.tensor([1.0, 0.0]),
        "long_view_mask": torch.tensor([True, False]),
        "long_view": torch.tensor([1.0, 0.0]),
    }

    loss, task_losses = _epoch_loss(
        predictions,
        batch,
        torch.tensor(1.0),
        torch.tensor(1.0),
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert set(task_losses) == {"watch_smooth_l1", "like_bce_weighted", "long_view_bce_weighted"}
    assert predictions["watch_log_ratio"].grad is not None
    assert predictions["like_logit"].grad is not None
    assert predictions["long_view_logit"].grad is not None


def test_faiss_candidates_flow_through_long_view_reranker(spark):
    retriever = TwoTower(2, 3, embedding_dim=4, hidden_dim=8)
    ranker = MultiTaskRanker(2, 3, embedding_dim=4, shared_dim=8)
    vectors = (
        retriever.encode_videos(torch.arange(3), torch.zeros((3, 3), dtype=torch.float32))
        .detach()
        .numpy()
        .astype(np.float32)
    )
    index = faiss.IndexFlatIP(4)
    index.add(vectors)
    positive = spark.createDataFrame(
        [(1, 2, 1, 12, 1, 0, 0.0, 0.0, 0, 0.0, 0.0)],
        [
            "user_id",
            "video_id",
            "tab",
            "event_hour",
            "label_duration_engaged",
            "user_history_count",
            "user_history_engagement_rate",
            "user_history_watch_ratio",
            "video_history_count",
            "video_history_engagement_rate",
            "video_history_watch_ratio",
        ],
    )

    result = rerank_faiss_positive_queries(
        ranker,
        retriever,
        index,
        {
            "history": np.zeros((3, 3), dtype=np.float32),
            "duration_ms": np.full(3, 12000, dtype=np.float32),
        },
        positive,
        torch.device("cpu"),
        retrieve_k=3,
        batch_size=1,
    )

    assert result["positive_queries"] == 1
    assert result["faiss_positive_recall_at_100"] == 1.0
    assert result["reranked_positive_target_median_rank_conditional_on_retrieval"] in {
        1.0,
        2.0,
        3.0,
    }


def test_like_loss_remains_finite_without_valid_durations():
    predictions = {
        name: torch.ones(2, requires_grad=True)
        for name in ("watch_log_ratio", "long_view_logit", "like_logit")
    }
    batch = {
        "watch": torch.zeros(2),
        "watch_mask": torch.zeros(2, dtype=torch.bool),
        "long_view": torch.zeros(2),
        "long_view_mask": torch.zeros(2, dtype=torch.bool),
        "like": torch.tensor([1.0, 0.0]),
    }
    loss, parts = _epoch_loss(predictions, batch, torch.tensor(1.0), torch.tensor(1.0))
    loss.backward()
    assert torch.isfinite(loss)
    assert parts["watch_smooth_l1"] == parts["long_view_bce_weighted"] == 0
    assert predictions["like_logit"].grad.abs().sum() > 0


def test_catalog_trial_masks_positive_from_uniform_candidates():
    from honestfeed.retrieval.tuning import _fit_trial

    rows = pd.DataFrame(
        {
            "user_id": [0, 1],
            "video_id": [0, 0],
            "label_duration_engaged": [1, 1],
            **{
                f"{entity}_history_{feature}": [0, 0]
                for entity in ("user", "video")
                for feature in ("count", "engagement_rate", "watch_ratio")
            },
        }
    )
    _, losses = _fit_trial(
        rows,
        2,
        1,
        device=torch.device("cpu"),
        epochs=1,
        batch_size=2,
        seed=42,
        catalog=np.zeros((1, 3), dtype=np.float32),
    )
    assert losses == [0.0]
