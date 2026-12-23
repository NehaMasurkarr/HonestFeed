"""Train normal-exposure baselines and evaluate both logged holdouts."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import joblib
import pyspark
import sklearn
from pyspark.sql import SparkSession

from honestfeed.baselines.models import (
    DEFAULT_HASH_DIMENSION,
    DEFAULT_K_VALUES,
    evaluate_logistic,
    evaluate_popularity,
    fit_logistic_regression,
    fit_popularity,
    new_hasher,
    usable_labeled_rows,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def train_and_evaluate(data_dir: Path, output_dir: Path, spark: SparkSession) -> dict[str, Any]:
    quality_path = data_dir / "data_quality_report.json"
    if not quality_path.is_file():
        raise FileNotFoundError(f"Run the data pipeline first; missing {quality_path}")
    quality_report = json.loads(quality_path.read_text(encoding="utf-8"))
    normal = spark.read.parquet(str(data_dir / "interactions" / "normal"))
    randomized = spark.read.parquet(str(data_dir / "interactions" / "randomized"))
    train = normal.where("split = 'train'").orderBy(
        "time_ms", "user_id", "video_id", "tab", "label_duration_engaged"
    )
    normal_test = normal.where("split = 'test'")
    randomized_test = randomized.where("split = 'test'")
    train_count = usable_labeled_rows(train).count()
    if not train_count:
        raise ValueError("Normal-exposure training split contains no valid duration labels")

    popularity, popularity_info = fit_popularity(train)
    hasher = new_hasher(DEFAULT_HASH_DIMENSION)
    logistic, logistic_info = fit_logistic_regression(train, hasher)

    holdouts = {
        "normal": {"frame": normal_test, "exposure": "normal"},
        "randomized": {"frame": randomized_test, "exposure": "randomized"},
    }
    evaluations: dict[str, Any] = {}
    for name, holdout in holdouts.items():
        frame = holdout["frame"]
        metrics = {
            "popularity": evaluate_popularity(
                frame,
                popularity,
                prior=popularity_info["positive_rate_prior"],
                k_values=DEFAULT_K_VALUES,
            ),
            "logistic_regression": evaluate_logistic(
                frame,
                logistic,
                hasher,
                k_values=DEFAULT_K_VALUES,
            ),
        }
        evaluations[name] = {
            "exposure_group": holdout["exposure"],
            "split": "test",
            "metrics": metrics,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": logistic,
            "hasher": hasher,
            "target": "label_duration_engaged",
            "feature_columns": [
                "user_id", "video_id", "tab", "event_hour", "duration_seconds",
                "user_history_count", "user_history_engagement_rate",
                "user_history_watch_ratio", "video_history_count",
                "video_history_engagement_rate", "video_history_watch_ratio",
            ],
            "hash_dimensions": DEFAULT_HASH_DIMENSION,
            "seed": 42,
        },
        output_dir / "logistic_regression.joblib",
        compress=3,
    )
    _write_json(
        output_dir / "popularity.json",
        {
            "target": "label_duration_engaged",
            "smoothing_impressions": popularity_info["smoothing_impressions"],
            "positive_rate_prior": popularity_info["positive_rate_prior"],
            "unknown_video_score": popularity_info["unknown_video_score"],
            "video_scores": {str(key): value for key, value in popularity.items()},
        },
    )
    results = {
        "dataset": "KuaiRand-Pure",
        "target": "duration-engaged interaction: duration-aware long-view rule",
        "training": {
            "exposure": "normal",
            "split": "train only",
            "rows_with_valid_target": train_count,
            "positive_rate": logistic_info["positive_rate"],
            "popularity": popularity_info,
            "logistic_regression": logistic_info,
        },
        "data_split": {
            "timestamp_cutoffs_ms": quality_report["timestamp_cutoffs_ms"],
            "timestamp_cutoff_utc_dates": quality_report["timestamp_cutoff_utc_dates"],
            "all_row_counts": quality_report["output_split_rows"],
        },
        "features": {
            "categorical": ["user_id", "video_id", "tab", "event_hour", "duration_bin"],
            "numeric": [
                "log1p(duration_seconds)", "log1p(user_history_count)",
                "user_history_engagement_rate", "user_history_watch_ratio",
                "log1p(video_history_count)", "video_history_engagement_rate",
                "video_history_watch_ratio",
            ],
            "excluded": [
                "all same-interaction labels and watch outcomes",
                "monthly video statistics without an as-of timestamp",
                "user/video snapshot tables without point-in-time availability",
            ],
            "history": "strictly prior timestamp, exposure-specific pipeline windows",
        },
        "evaluation": {
            "candidate_set": (
                "Valid-duration logged holdout impressions grouped by (user_id, source date, tab). "
                "This is a logged-impression proxy, not an original slate or full catalog."
            ),
            "relevance": "label_duration_engaged == 1",
            "ranking_k": list(DEFAULT_K_VALUES),
            "auc": "row-level ROC AUC across valid-duration logged impressions",
            "ranking_metrics": (
                "Macro over groups with at least two candidates and at least one positive; "
                "singleton and zero-positive groups excluded."
            ),
            "holdouts": evaluations,
        },
        "versions": {
            "python": platform.python_version(),
            "pyspark": pyspark.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "artifacts": {
            "logistic": "logistic_regression.joblib",
            "popularity": "popularity.json",
        },
        "limitations": [
            "Logged impressions do not define the complete catalog or the true request slate.",
            "Exposure policies and balance differ; cross-group metrics are not causal estimates.",
            "No logged propensities are available; no IPS or policy-value estimate is reported.",
            "Hashed sparse IDs can collide; convergence status is reported, not assumed.",
            (
                "Metrics exclude zero-duration rows because duration-engaged labels "
                "are undefined there."
            ),
        ],
    }
    _write_json(output_dir / "evaluation.json", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/baselines"))
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.master(args.master)
        .appName("honestfeed-baseline-training")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.default.parallelism", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        results = train_and_evaluate(args.data_dir, args.output_dir, spark)
        print(json.dumps(results["evaluation"]["holdouts"], indent=2))
        print(f"\nSaved local baseline artifacts and results to {args.output_dir}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
