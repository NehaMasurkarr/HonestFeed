"""Leakage-safe baseline estimators and logged-impression metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import numpy as np
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score

TARGET = "label_duration_engaged"
FEATURE_COLUMNS = (
    "user_id",
    "video_id",
    "tab",
    "event_hour",
    "duration_seconds",
    "user_history_count",
    "user_history_engagement_rate",
    "user_history_watch_ratio",
    "video_history_count",
    "video_history_engagement_rate",
    "video_history_watch_ratio",
)
EVALUATION_COLUMNS = (
    *FEATURE_COLUMNS,
    TARGET,
    "time_ms",
    "date",
    "source_log",
)
DEFAULT_HASH_DIMENSION = 1 << 18
DEFAULT_K_VALUES = (5, 10)
BATCH_SIZE = 8_192


def usable_labeled_rows(frame: DataFrame) -> DataFrame:
    """Keep outcomes defined by positive video duration."""
    return frame.where(F.col(TARGET).isNotNull()).select(*EVALUATION_COLUMNS)


def feature_dict(row: Any) -> dict[str, float]:
    """Convert a Spark Row or mapping to fixed, outcome-free features."""
    get = row.__getitem__
    result = {
        f"user={get('user_id')}": 1.0,
        f"video={get('video_id')}": 1.0,
        f"tab={get('tab')}": 1.0,
        f"hour={get('event_hour')}": 1.0,
    }
    duration = float(get("duration_seconds") or 0.0)
    result[f"duration_bin={int(math.log2(duration + 1.0))}"] = 1.0
    result["duration_log"] = math.log1p(max(duration, 0.0))

    for name in ("user", "video"):
        count = max(float(get(f"{name}_history_count") or 0.0), 0.0)
        result[f"{name}_history_log_count"] = math.log1p(count)
        engagement = get(f"{name}_history_engagement_rate")
        if engagement is not None:
            result[f"{name}_history_engagement_rate"] = float(engagement)
        watch_ratio = get(f"{name}_history_watch_ratio")
        if watch_ratio is not None:
            result[f"{name}_history_watch_ratio"] = min(max(float(watch_ratio), 0.0), 10.0)
    return result


def new_hasher(n_features: int = DEFAULT_HASH_DIMENSION) -> FeatureHasher:
    return FeatureHasher(
        n_features=n_features,
        input_type="dict",
        alternate_sign=False,
        dtype=np.float32,
    )


def _feature_batches(frame: DataFrame, batch_size: int = BATCH_SIZE) -> Iterable[list[Any]]:
    batch: list[Any] = []
    for row in frame.select(*EVALUATION_COLUMNS).toLocalIterator():
        batch.append(row)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def fit_logistic_regression(
    train_frame: DataFrame,
    hasher: FeatureHasher,
    *,
    seed: int = 42,
) -> tuple[SGDClassifier, dict[str, Any]]:
    """Fit a hashed sparse logistic model on normal-exposure training rows only."""
    train = usable_labeled_rows(train_frame)
    labels: list[int] = []

    def examples() -> Iterable[dict[str, float]]:
        for row in train.toLocalIterator():
            labels.append(int(row[TARGET]))
            yield feature_dict(row)

    matrix = hasher.transform(examples())
    target = np.asarray(labels, dtype=np.int8)
    if target.size == 0 or np.unique(target).size != 2:
        raise ValueError("Logistic regression requires non-empty training data with both classes")

    model = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        max_iter=100,
        tol=1e-3,
        random_state=seed,
        average=True,
    )
    model.fit(matrix, target)
    converged = int(model.n_iter_) < model.max_iter
    return model, {
        "rows": int(target.size),
        "positive_rate": float(target.mean()),
        "hash_dimensions": int(hasher.n_features),
        "iterations": int(model.n_iter_),
        "converged": converged,
        "solver": "SGDClassifier(loss='log_loss', average=True)",
        "regularization_alpha": model.alpha,
        "seed": seed,
    }


def fit_popularity(
    train_frame: DataFrame,
    *,
    smoothing: float = 20.0,
) -> tuple[dict[int, float], dict[str, Any]]:
    """Estimate smoothed item engagement rates using normal training outcomes."""
    train = usable_labeled_rows(train_frame)
    prior = float(train.agg(F.avg(F.col(TARGET)).alias("prior")).first()["prior"] or 0.0)
    counts = (
        train.groupBy("video_id")
        .agg(
            F.count(F.lit(1)).alias("impressions"),
            F.sum(F.col(TARGET)).alias("engaged"),
        )
        .collect()
    )
    scores = {
        int(row["video_id"]): float(
            (row["engaged"] + smoothing * prior)
            / (row["impressions"] + smoothing)
        )
        for row in counts
    }
    return scores, {
        "training_rows": int(train.count()),
        "positive_rate_prior": prior,
        "smoothing_impressions": smoothing,
        "known_videos": len(scores),
        "unknown_video_score": prior,
    }


def _ranking_metrics(
    grouped: dict[tuple[int, int, int], list[tuple[float, int, int, int]]],
    k_values: tuple[int, ...],
) -> dict[str, Any]:
    totals = {
        k: {"recall": 0.0, "ndcg": 0.0}
        for k in k_values
    }
    query_count = 0
    candidate_counts: list[int] = []
    multi_candidate_groups = 0
    positive_multi_candidate_groups = 0

    for candidates in grouped.values():
        positives = sum(label for _, label, _, _ in candidates)
        candidate_counts.append(len(candidates))
        if len(candidates) < 2:
            continue
        multi_candidate_groups += 1
        if positives == 0:
            continue
        positive_multi_candidate_groups += 1
        query_count += 1
        ranked = sorted(candidates, key=lambda item: (-item[0], item[2], item[3]))
        for k in k_values:
            top = ranked[:k]
            found = sum(label for _, label, _, _ in top)
            dcg = sum(
                label / math.log2(rank + 2.0)
                for rank, (_, label, _, _) in enumerate(top)
            )
            ideal_count = min(positives, k)
            ideal = sum(1.0 / math.log2(rank + 2.0) for rank in range(ideal_count))
            totals[k]["recall"] += found / positives
            totals[k]["ndcg"] += dcg / ideal

    return {
        "candidate_set": "observed holdout impressions grouped by (user_id, source date, tab)",
        "candidate_unit": (
            "One eligible logged impression; repeated video impressions remain separate."
        ),
        "query_groups": len(grouped),
        "multi_candidate_groups": multi_candidate_groups,
        "queries_with_positive": query_count,
        "positive_multi_candidate_groups": positive_multi_candidate_groups,
        "mean_candidates_per_query": (
            float(np.mean(candidate_counts)) if candidate_counts else 0.0
        ),
        "recall_ndcg": {
            str(k): {
                "recall": totals[k]["recall"] / query_count if query_count else None,
                "ndcg": totals[k]["ndcg"] / query_count if query_count else None,
            }
            for k in k_values
        },
    }


def _summarize_predictions(
    labels: list[int],
    scores: list[float],
    grouped: dict[tuple[int, int, int], list[tuple[float, int, int, int]]],
    k_values: tuple[int, ...],
) -> dict[str, Any]:
    target = np.asarray(labels, dtype=np.int8)
    predictions = np.asarray(scores, dtype=np.float64)
    auc = float(roc_auc_score(target, predictions)) if np.unique(target).size == 2 else None
    return {
        "impressions": int(target.size),
        "positive_impressions": int(target.sum()),
        "positive_rate": float(target.mean()) if target.size else None,
        "auc": auc,
        **_ranking_metrics(grouped, k_values),
    }


def evaluate_popularity(
    frame: DataFrame,
    popularity: dict[int, float],
    *,
    prior: float,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
) -> dict[str, Any]:
    labels: list[int] = []
    scores: list[float] = []
    grouped: dict[tuple[int, int, int], list[tuple[float, int, int, int]]] = defaultdict(list)
    for row in usable_labeled_rows(frame).toLocalIterator():
        label = int(row[TARGET])
        video_id = int(row["video_id"])
        score = popularity.get(video_id, prior)
        key = (int(row["user_id"]), int(row["date"]), int(row["tab"]))
        labels.append(label)
        scores.append(score)
        grouped[key].append((score, label, video_id, int(row["time_ms"])))
    return _summarize_predictions(labels, scores, grouped, k_values)


def evaluate_logistic(
    frame: DataFrame,
    model: SGDClassifier,
    hasher: FeatureHasher,
    *,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
) -> dict[str, Any]:
    labels: list[int] = []
    scores: list[float] = []
    grouped: dict[tuple[int, int, int], list[tuple[float, int, int, int]]] = defaultdict(list)
    for batch in _feature_batches(usable_labeled_rows(frame)):
        matrix: csr_matrix = hasher.transform(feature_dict(row) for row in batch)
        probabilities = model.predict_proba(matrix)[:, 1]
        for row, raw_score in zip(batch, probabilities, strict=True):
            label = int(row[TARGET])
            score = float(raw_score)
            video_id = int(row["video_id"])
            key = (int(row["user_id"]), int(row["date"]), int(row["tab"]))
            labels.append(label)
            scores.append(score)
            grouped[key].append((score, label, video_id, int(row["time_ms"])))
    return _summarize_predictions(labels, scores, grouped, k_values)
