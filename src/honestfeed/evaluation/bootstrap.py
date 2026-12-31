"""User-level bootstrap for AUC, Recall@K and NDCG@K."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


class WeightedAUC:
    """ROC AUC with per-row weights. Sorting happens once so replicates stay cheap."""

    def __init__(self, labels: np.ndarray, scores: np.ndarray) -> None:
        self.order = np.argsort(scores, kind="stable")
        ordered = np.asarray(scores)[self.order]
        self.starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
        self.positive = np.asarray(labels)[self.order].astype(bool)

    def __call__(self, weights: np.ndarray) -> float:
        weights = weights[self.order]
        positive = np.add.reduceat(weights * self.positive, self.starts)
        negative = np.add.reduceat(weights * ~self.positive, self.starts)
        below = np.cumsum(negative) - negative
        total = positive.sum() * negative.sum()
        return float((positive * (below + 0.5 * negative)).sum() / total) if total else np.nan


def bucket_metrics(
    frame: pd.DataFrame, scores: np.ndarray, k_values: tuple[int, ...] = (5, 10)
) -> pd.DataFrame:
    """Recall and NDCG for each (user, date, tab) bucket with 2+ rows and a positive."""
    data = frame[["user_id", "date", "tab", "video_id", "time_ms", "label"]].assign(score=scores)
    keys = ["user_id", "date", "tab"]
    data = data.sort_values(
        [*keys, "score", "video_id", "time_ms"], ascending=[True, True, True, False, True, True]
    )
    groups = data.groupby(keys, sort=False)
    data["rank"] = groups.cumcount()
    data["size"] = groups["label"].transform("size")
    data["positives"] = groups["label"].transform("sum")
    data = data[(data["size"] >= 2) & (data["positives"] > 0)]
    discount = 1.0 / np.log2(np.arange(max(k_values)) + 2.0)
    ideal = np.r_[0.0, np.cumsum(discount)]
    columns = {}
    for k in k_values:
        top = data["rank"].to_numpy() < k
        hit = np.where(top, data["label"], 0)
        gain = hit * discount[np.minimum(data["rank"].to_numpy(), len(discount) - 1)]
        columns[f"recall@{k}"] = hit / data["positives"]
        columns[f"ndcg@{k}"] = gain / ideal[np.minimum(data["positives"], k)]
    return data.assign(**columns).groupby(keys, sort=False)[list(columns)].sum().reset_index()


def user_weights(user_count: int, replicates: int, seed: int) -> np.ndarray:
    """How often each user is drawn in each replicate (users sampled with replacement)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(user_count, np.full(user_count, 1.0 / user_count), size=replicates)


def summarize(point: float, draws: np.ndarray) -> dict[str, float]:
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return {"value": float(point), "ci_low": float(low), "ci_high": float(high)}


def evaluate_models(
    frame: pd.DataFrame,
    scores: dict[str, np.ndarray],
    *,
    reference: str,
    k_values: tuple[int, ...] = (5, 10),
    replicates: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Point estimates, 95% intervals, and paired differences against one model."""
    users, codes = np.unique(frame["user_id"].to_numpy(), return_inverse=True)
    draws_by_user = user_weights(len(users), replicates, seed)
    statistics: dict[str, dict[str, Callable[[np.ndarray], float]]] = {}
    for name, score in scores.items():
        auc = WeightedAUC(frame["label"].to_numpy(), score)
        buckets = bucket_metrics(frame, score, k_values)
        bucket_codes = np.searchsorted(users, buckets["user_id"].to_numpy())
        metrics: dict[str, Callable[[np.ndarray], float]] = {
            "auc": lambda weight, auc=auc: auc(weight[codes])
        }
        for column in buckets.columns.drop(["user_id", "date", "tab"]):
            values = buckets[column].to_numpy()
            metrics[column] = lambda weight, values=values, index=bucket_codes: float(
                np.average(values, weights=weight[index])
            )
        statistics[name] = metrics

    ones = np.ones(len(users))
    points = {m: {k: f(ones) for k, f in s.items()} for m, s in statistics.items()}
    draws = {
        m: {k: np.array([f(weight) for weight in draws_by_user]) for k, f in s.items()}
        for m, s in statistics.items()
    }
    return {
        "impressions": len(frame),
        "users": len(users),
        "positive_rate": float(frame["label"].mean()),
        "models": {
            m: {k: summarize(points[m][k], draws[m][k]) for k in points[m]} for m in points
        },
        f"difference_vs_{reference}": {
            m: {
                k: summarize(
                    points[m][k] - points[reference][k], draws[m][k] - draws[reference][k]
                )
                for k in points[m]
            }
            for m in points
            if m != reference
        },
    }


def hit_rate_interval(
    user_ids: np.ndarray, hits: np.ndarray, *, replicates: int = 1000, seed: int = 42
) -> dict[str, float]:
    """Interval for a mean over queries, resampling users rather than queries."""
    users, codes = np.unique(user_ids, return_inverse=True)
    totals = np.bincount(codes, weights=hits)
    counts = np.bincount(codes)
    weights = user_weights(len(users), replicates, seed)
    return summarize(hits.mean(), (weights @ totals) / (weights @ counts))
