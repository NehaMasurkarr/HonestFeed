from __future__ import annotations

from honestfeed.baselines.models import (
    EVALUATION_COLUMNS,
    _ranking_metrics,
    evaluate_logistic,
    feature_dict,
    fit_logistic_regression,
    fit_popularity,
    new_hasher,
)


def _example(index: int, label: int, date: int = 20220507) -> dict[str, int | float | str]:
    return {
        "user_id": index % 4,
        "video_id": index % 2,
        "tab": 1,
        "event_hour": index % 24,
        "duration_seconds": 20.0,
        "user_history_count": index,
        "user_history_engagement_rate": 0.5,
        "user_history_watch_ratio": 0.75,
        "video_history_count": index + 2,
        "video_history_engagement_rate": 0.25,
        "video_history_watch_ratio": 0.5,
        "label_duration_engaged": label,
        "time_ms": 1_651_800_000_000 + index,
        "date": date,
        "source_log": "standard_late",
    }


def test_feature_vector_ignores_current_row_outcomes():
    positive = _example(1, 1)
    negative = {**positive, "label_duration_engaged": 0, "label_watch_time_ms": 1000}

    assert feature_dict(positive) == feature_dict(negative)
    assert not any("label" in name or "watch_time" in name for name in feature_dict(positive))


def test_ranking_metrics_use_positive_queries_and_binary_relevance():
    groups = {
        (1, 20220507, 1): [(0.9, 1, 1, 1), (0.8, 0, 2, 2), (0.1, 0, 3, 3)],
        (2, 20220507, 1): [(0.9, 0, 1, 1), (0.1, 1, 2, 2)],
        (3, 20220507, 1): [(0.5, 0, 1, 1)],
    }

    metrics = _ranking_metrics(groups, (1, 2))

    assert metrics["query_groups"] == 3
    assert metrics["multi_candidate_groups"] == 2
    assert metrics["queries_with_positive"] == 2
    assert metrics["positive_multi_candidate_groups"] == 2
    assert metrics["mean_candidates_per_query"] == 2.0
    assert metrics["recall_ndcg"]["1"]["recall"] == 0.5
    assert metrics["recall_ndcg"]["1"]["ndcg"] == 0.5
    assert metrics["recall_ndcg"]["2"]["recall"] == 1.0


def test_sparse_logistic_fit_and_logged_holdout_evaluation(spark):
    rows = [_example(i, int(i % 2 == 0), date=20220504) for i in range(80)]
    training = spark.createDataFrame(
        [tuple(row[column] for column in EVALUATION_COLUMNS) for row in rows],
        schema=list(EVALUATION_COLUMNS),
    )
    popularity, popularity_info = fit_popularity(training)
    model, info = fit_logistic_regression(training, new_hasher(4096), seed=7)
    holdout_rows = [_example(i + 100, int(i % 2 == 0)) for i in range(20)]
    holdout = spark.createDataFrame(
        [tuple(row[column] for column in EVALUATION_COLUMNS) for row in holdout_rows],
        schema=list(EVALUATION_COLUMNS),
    )

    metrics = evaluate_logistic(holdout, model, new_hasher(4096), k_values=(1, 5))

    assert info["rows"] == 80
    assert info["positive_rate"] == 0.5
    assert popularity_info["training_rows"] == 80
    assert popularity[0] > popularity_info["positive_rate_prior"]
    assert popularity[1] < popularity_info["positive_rate_prior"]
    assert metrics["impressions"] == 20
    assert metrics["candidate_set"].startswith("observed holdout impressions")
    assert metrics["auc"] is not None
    assert metrics["queries_with_positive"] == 2
