"""Leakage-aware local Spark preparation for KuaiRand-Pure."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

LOG_COLUMNS = (
    "user_id", "video_id", "date", "hourmin", "time_ms", "is_click", "is_like",
    "is_follow", "is_comment", "is_forward", "is_hate", "long_view", "play_time_ms",
    "duration_ms", "profile_stay_time", "comment_stay_time", "is_profile_enter", "is_rand",
    "tab",
)
LOG_FILES = {
    "log_standard_4_08_to_4_21_pure.csv": ("normal", "standard_early"),
    "log_standard_4_22_to_5_08_pure.csv": ("normal", "standard_late"),
    "log_random_4_22_to_5_08_pure.csv": ("randomized", "randomized_late"),
}
INTEGER_COLUMNS = set(LOG_COLUMNS)
FEEDBACK_COLUMNS = (
    "is_click", "is_like", "is_follow", "is_comment", "is_forward", "is_hate", "long_view",
    "is_profile_enter",
)
TIMEZONE = "Asia/Shanghai"


def _cast_columns(frame: DataFrame, integer_columns: set[str]) -> DataFrame:
    expressions = []
    for column in frame.columns:
        value = (
            F.trim(F.col(column))
            if isinstance(frame.schema[column].dataType, StringType)
            else F.col(column)
        )
        target_type = "long" if column in integer_columns else "string"
        expressions.append(value.cast(target_type).alias(column))
    return frame.select(*expressions)


def read_csv(spark: SparkSession, path: Path) -> DataFrame:
    return spark.read.option("header", True).option("inferSchema", False).csv(str(path))


def clean_interactions(frame: DataFrame, exposure_type: str, source_log: str) -> DataFrame:
    missing = set(LOG_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Interaction log is missing required columns: {sorted(missing)}")
    typed = _cast_columns(frame.select(*LOG_COLUMNS), INTEGER_COLUMNS)
    invalid_feedback = F.lit(False)
    for name in (*FEEDBACK_COLUMNS, "is_rand"):
        invalid_feedback = invalid_feedback | F.col(name).isNull() | ~F.col(name).isin(0, 1)
    invalid = typed.where(
        F.col("user_id").isNull() | F.col("video_id").isNull() | F.col("time_ms").isNull()
        | F.col("play_time_ms").isNull() | (F.col("time_ms") <= 0)
        | (F.col("play_time_ms") < 0) | (F.col("duration_ms") < 0)
        | F.to_date(F.col("date").cast("string"), "yyyyMMdd").isNull()
        | (F.col("tab") < 0) | (F.col("tab") > 14) | invalid_feedback
    ).limit(1).count()
    if invalid:
        raise ValueError(f"{source_log} contains invalid identity, time, feedback, or tab values")
    return (
        typed.dropDuplicates()
        .withColumn("exposure_type", F.lit(exposure_type))
        .withColumn("source_log", F.lit(source_log))
    )


def add_interaction_features(frame: DataFrame) -> DataFrame:
    duration = F.col("duration_ms")
    play_time = F.col("play_time_ms")
    ratio = F.when(duration > 0, play_time.cast("double") / duration)
    long_view_rule = F.when(duration <= 18000, play_time >= duration).otherwise(
        play_time >= 18000
    )
    valid_play_rule = F.when(duration <= 7000, play_time >= duration).otherwise(
        play_time > 7000
    )
    result = (
        frame.withColumn(
            "event_date", F.to_date(F.col("date").cast("string"), "yyyyMMdd")
        )
        .withColumn("event_hour", F.floor(F.col("hourmin") / 100).cast("int"))
        .withColumn("duration_seconds", duration.cast("double") / 1000.0)
        .withColumn("watch_ratio", ratio)
        .withColumn("capped_watch_ratio", F.least(ratio, F.lit(1.0)))
        .withColumn("label_completion", F.when(duration > 0, (play_time >= duration).cast("int")))
        .withColumn("label_valid_play", F.when(duration > 0, valid_play_rule.cast("int")))
        .withColumn("label_duration_engaged", F.when(duration > 0, long_view_rule.cast("int")))
        .withColumnRenamed("play_time_ms", "label_watch_time_ms")
    )
    for name in FEEDBACK_COLUMNS:
        result = result.withColumnRenamed(name, f"label_{name}")
    return result


def add_history_features(frame: DataFrame) -> DataFrame:
    """Add strictly earlier, exposure-specific user and video history features."""
    result = frame
    for entity, prefix in (("user_id", "user"), ("video_id", "video")):
        partition_columns = [entity]
        if "exposure_type" in result.columns:
            partition_columns.insert(0, "exposure_type")
        prior = (
            Window.partitionBy(*partition_columns).orderBy(F.col("time_ms"))
            .rangeBetween(Window.unboundedPreceding, -1)
        )
        result = (
            result.withColumn(f"{prefix}_history_count", F.count(F.lit(1)).over(prior))
            .withColumn(
                f"{prefix}_history_engagement_rate",
                F.avg(F.col("label_long_view").cast("double")).over(prior),
            )
            .withColumn(f"{prefix}_history_watch_ratio", F.avg("watch_ratio").over(prior))
        )
    return result


def assign_splits(frame: DataFrame, train_cutoff_ms: int, validation_cutoff_ms: int) -> DataFrame:
    if train_cutoff_ms >= validation_cutoff_ms:
        raise ValueError("Training cutoff must precede validation cutoff")
    return frame.withColumn(
        "split",
        F.when(F.col("time_ms") <= train_cutoff_ms, "train")
        .when(F.col("time_ms") <= validation_cutoff_ms, "validation")
        .otherwise("test"),
    )


def build_user_features(frame: DataFrame) -> DataFrame:
    integer_columns = {
        "user_id", "is_lowactive_period", "is_live_streamer", "is_video_author",
        "follow_user_num", "fans_user_num", "friend_user_num", "register_days",
        *(f"onehot_feat{i}" for i in range(18)),
    }
    typed = _cast_columns(frame, integer_columns)
    for column in typed.columns:
        if column != "user_id":
            typed = typed.withColumn(f"{column}_missing", F.col(column).isNull().cast("int"))
    return typed.withColumn(
        "follow_fan_ratio",
        F.when(
            F.col("fans_user_num").isNotNull(),
            F.col("follow_user_num") / (F.col("fans_user_num") + 1.0),
        ),
    )


def build_video_features(frame: DataFrame) -> DataFrame:
    integer_columns = {
        "video_id", "author_id", "visible_status", "server_width", "server_height",
        "music_id", "music_type", "video_duration",
    }
    typed = _cast_columns(frame, integer_columns)
    return (
        typed.withColumn("video_duration_seconds", F.col("video_duration") / 1000.0)
        .withColumn(
            "aspect_ratio",
            F.when(
                F.col("server_height") > 0,
                F.col("server_width") / F.col("server_height"),
            ),
        )
        .withColumn(
            "tag_count",
            F.when(
                F.col("tag").isNotNull() & (F.trim(F.col("tag")) != ""),
                F.size(F.split("tag", ",")),
            )
            .otherwise(F.lit(0)),
        )
        .withColumn("upload_date", F.to_date("upload_dt", "yyyy-MM-dd"))
    )


def _missing_counts(frame: DataFrame) -> dict[str, int]:
    expressions = []
    for name in frame.columns:
        missing = F.col(name).isNull()
        if isinstance(frame.schema[name].dataType, StringType):
            missing = missing | (F.trim(F.col(name)) == "")
        expressions.append(F.sum(missing.cast("long")).alias(name))
    values = frame.agg(*expressions).first().asDict()
    return {name: int(value or 0) for name, value in values.items()}


def _log_audit(frame: DataFrame, source: str) -> dict[str, Any]:
    count = frame.count()
    exact_duplicates = count - frame.dropDuplicates().count()
    event_key_duplicates = count - frame.dropDuplicates(
        ["user_id", "video_id", "time_ms", "tab"]
    ).count()
    timestamp = F.timestamp_millis("time_ms")
    long_view_rule = F.when(
        F.col("duration_ms") <= 18000,
        F.col("play_time_ms") >= F.col("duration_ms"),
    ).otherwise(F.col("play_time_ms") >= 18000)
    valid_play_rule = F.when(
        F.col("duration_ms") <= 7000,
        F.col("play_time_ms") >= F.col("duration_ms"),
    ).otherwise(F.col("play_time_ms") > 7000)
    metric_row = frame.agg(
        F.min("time_ms").alias("min_time_ms"),
        F.max("time_ms").alias("max_time_ms"),
        F.min("hourmin").alias("min_hourmin"),
        F.max("hourmin").alias("max_hourmin"),
        F.countDistinct("user_id").alias("users"),
        F.countDistinct("video_id").alias("videos"),
        F.sum((F.col("is_rand") == 1).cast("long")).alias("random_flag_rows"),
        F.sum((F.col("duration_ms") == 0).cast("long")).alias("zero_duration_rows"),
        F.sum((F.col("play_time_ms") > F.col("duration_ms")).cast("long")).alias(
            "play_exceeds_duration_rows"
        ),
        F.sum(
            (
                (F.col("duration_ms") > 0)
                & (F.col("long_view") != long_view_rule.cast("int"))
            ).cast("long")
        ).alias("long_view_rule_mismatch_positive_duration"),
        F.sum(
            (
                (F.col("duration_ms") > 0)
                & (valid_play_rule.cast("int") != F.col("is_click"))
            ).cast("long")
        ).alias("valid_play_vs_click_mismatch"),
        F.sum(
            (
                F.col("date")
                != F.date_format(
                    F.from_utc_timestamp(timestamp, TIMEZONE), "yyyyMMdd"
                ).cast("int")
            ).cast("long")
        ).alias("date_vs_shanghai_timestamp_mismatch"),
        *[F.avg(F.col(name).cast("double")).alias(f"rate_{name}") for name in FEEDBACK_COLUMNS],
    ).first().asDict()
    metrics = {
        name: (float(value) if name.startswith("rate_") else int(value))
        for name, value in metric_row.items()
        if value is not None
    }
    quantiles = frame.select(
        F.expr(
            "percentile_approx(duration_ms, array(0.0, 0.5, 0.9, 0.99, 1.0), 10000)"
        ).alias("duration_ms"),
        F.expr(
            "percentile_approx(play_time_ms, array(0.0, 0.5, 0.9, 0.99, 1.0), 10000)"
        ).alias("play_time_ms"),
    ).first().asDict()
    date_counts = frame.groupBy("date").count().orderBy("date").collect()
    tab_counts = frame.groupBy("tab").count().orderBy("tab").collect()
    return {
        "source": source,
        "rows": count,
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_event_key_rows": event_key_duplicates,
        "missing_by_column": _missing_counts(frame),
        "metrics": metrics,
        "duration_and_watch_time_quantiles_min_p50_p90_p99_max": {
            name: [int(value) if value is not None else None for value in values]
            for name, values in quantiles.items()
        },
        "rows_by_source_date": [
            {"date": int(row["date"]), "rows": int(row["count"])}
            for row in date_counts
        ],
        "rows_by_tab": [
            {"tab": int(row["tab"]), "rows": int(row["count"])}
            for row in tab_counts
        ],
    }


def _dimension_audit(frame: DataFrame, key: str) -> dict[str, Any]:
    count = frame.count()
    return {
        "rows": count,
        "duplicate_key_rows": count - frame.dropDuplicates([key]).count(),
        "missing_by_column": _missing_counts(frame),
    }


def run_pipeline(raw_dir: Path, output_dir: Path, spark: SparkSession) -> dict[str, Any]:
    data_dir = raw_dir / "KuaiRand-Pure" / "data"
    logs: dict[str, DataFrame] = {}
    log_audits = []
    for source, (exposure, period) in LOG_FILES.items():
        path = data_dir / source
        if not path.is_file():
            raise FileNotFoundError(f"Required KuaiRand-Pure file not found: {path}")
        raw = read_csv(spark, path)
        typed = _cast_columns(raw.select(*LOG_COLUMNS), INTEGER_COLUMNS)
        log_audits.append(_log_audit(typed, source))
        logs[source] = clean_interactions(raw, exposure, period)

    comparable_times = logs["log_standard_4_22_to_5_08_pure.csv"].select("time_ms")
    comparable_times = comparable_times.unionByName(
        logs["log_random_4_22_to_5_08_pure.csv"].select("time_ms")
    )
    time_bounds = comparable_times.agg(
        F.min("time_ms").alias("start_ms"), F.max("time_ms").alias("end_ms")
    ).first()
    span_ms = time_bounds["end_ms"] - time_bounds["start_ms"]
    cutoffs = [
        int(time_bounds["start_ms"] + span_ms * fraction)
        for fraction in (0.70, 0.85)
    ]
    train_cutoff, validation_cutoff = (int(value) for value in cutoffs)

    split_counts: dict[str, dict[str, int]] = {}
    for exposure in ("normal", "randomized"):
        selected = [frame for source, frame in logs.items() if LOG_FILES[source][0] == exposure]
        combined = selected[0]
        for frame in selected[1:]:
            combined = combined.unionByName(frame)
        features = assign_splits(
            add_history_features(add_interaction_features(combined)),
            train_cutoff,
            validation_cutoff,
        )
        split_rows = features.groupBy("split").count().collect()
        split_counts[exposure] = {row["split"]: int(row["count"]) for row in split_rows}
        (
            features.write.mode("overwrite")
            .partitionBy("split")
            .parquet(str(output_dir / "interactions" / exposure))
        )

    users_raw = read_csv(spark, data_dir / "user_features_pure.csv")
    videos_raw = read_csv(spark, data_dir / "video_features_basic_pure.csv")
    statistics_raw = read_csv(spark, data_dir / "video_features_statistic_pure.csv")
    build_user_features(users_raw).write.mode("overwrite").parquet(
        str(output_dir / "user_features")
    )
    build_video_features(videos_raw).write.mode("overwrite").parquet(
        str(output_dir / "video_features")
    )

    cutoff_dates = [
        spark.sql(
            f"SELECT date_format(timestamp_millis({value}), 'yyyy-MM-dd') AS day"
        ).first()["day"]
        for value in cutoffs
    ]
    report = {
        "dataset": "KuaiRand-Pure",
        "split_method": (
            "shared cutoffs at 70% and 85% of the elapsed time range between the "
            "minimum and maximum timestamps in the overlapping standard-late and "
            "randomized-late logs; the earlier standard-only period is necessarily "
            "in training"
        ),
        "timestamp_cutoffs_ms": {
            "train_through": train_cutoff,
            "validation_through": validation_cutoff,
        },
        "timestamp_cutoff_utc_dates": {
            "train_through": cutoff_dates[0],
            "validation_through": cutoff_dates[1],
        },
        "exposure_groups_kept_separate": True,
        "history_policy": (
            "Window range ends at current time_ms - 1; same-timestamp and future "
            "interactions do not contribute. History is partitioned by exposure group."
        ),
        "aggregate_video_statistics": {
            **_dimension_audit(statistics_raw, "video_id"),
            "used_as_event_features": False,
            "reason": (
                "Monthly/scenario aggregates have no row-level as-of timestamp, "
                "so their availability before an interaction cannot be established."
            ),
        },
        "input_logs": log_audits,
        "side_tables": {
            "user_features": _dimension_audit(users_raw, "user_id"),
            "video_features_basic": _dimension_audit(videos_raw, "video_id"),
        },
        "output_split_rows": split_counts,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "data_quality_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report