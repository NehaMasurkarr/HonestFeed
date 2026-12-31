from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from honestfeed.baselines.models import _ranking_metrics
from honestfeed.evaluation.bootstrap import (
    WeightedAUC,
    bucket_metrics,
    evaluate_models,
    hit_rate_interval,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    size = 600
    return pd.DataFrame(
        {
            "user_id": rng.integers(0, 60, size),
            "date": rng.integers(0, 2, size),
            "tab": rng.integers(0, 2, size),
            "video_id": rng.integers(0, 50, size),
            "time_ms": np.arange(size),
            "label": rng.integers(0, 2, size),
        }
    )


def test_weighted_auc_matches_sklearn_with_ties(frame):
    rng = np.random.default_rng(1)
    scores = rng.integers(0, 8, len(frame)).astype(float)
    weights = rng.integers(0, 4, len(frame))
    expected = roc_auc_score(frame["label"], scores, sample_weight=weights)
    assert WeightedAUC(frame["label"].to_numpy(), scores)(weights) == pytest.approx(expected)


def test_bucket_metrics_match_the_baseline_implementation(frame):
    scores = np.random.default_rng(2).integers(0, 5, len(frame)).astype(float)
    grouped: dict = {}
    for row, score in zip(frame.itertuples(), scores, strict=True):
        grouped.setdefault((row.user_id, row.date, row.tab), []).append(
            (score, row.label, row.video_id, row.time_ms)
        )
    expected = _ranking_metrics(grouped, (2, 5))["recall_ndcg"]
    actual = bucket_metrics(frame, scores, (2, 5)).mean()
    for k in (2, 5):
        assert actual[f"recall@{k}"] == pytest.approx(expected[str(k)]["recall"])
        assert actual[f"ndcg@{k}"] == pytest.approx(expected[str(k)]["ndcg"])


def test_intervals_contain_the_estimate_and_identical_models_do_not_differ(frame):
    scores = frame["label"] + np.random.default_rng(3).normal(size=len(frame))
    report = evaluate_models(
        frame, {"a": scores.to_numpy(), "b": scores.to_numpy()}, reference="a", replicates=100
    )
    for metric in report["models"]["a"].values():
        assert metric["ci_low"] <= metric["value"] <= metric["ci_high"]
    for metric in report["difference_vs_a"]["b"].values():
        assert metric["ci_low"] == metric["ci_high"] == 0


def test_resampling_users_widens_intervals_for_correlated_queries():
    hits = np.repeat([0.0, 1.0] * 10, 50)
    by_user = hit_rate_interval(np.repeat(np.arange(20), 50), hits, replicates=300)
    by_query = hit_rate_interval(np.arange(1000), hits, replicates=300)
    assert by_user["ci_high"] - by_user["ci_low"] > 3 * (by_query["ci_high"] - by_query["ci_low"])
