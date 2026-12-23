from __future__ import annotations

import pytest
from pyspark.sql.types import LongType, StringType, StructField, StructType

from honestfeed.data.pipeline import (
    LOG_COLUMNS,
    add_history_features,
    add_interaction_features,
    assign_splits,
    build_user_features,
    build_video_features,
    clean_interactions,
)


def _log_row(**overrides: int) -> dict[str, int]:
    row = {column: 0 for column in LOG_COLUMNS}
    row.update(
        user_id=1,
        video_id=10,
        date=20220422,
        time_ms=100,
        duration_ms=10000,
        play_time_ms=5000,
        tab=1,
    )
    row.update(overrides)
    return row


def test_cleaning_removes_only_exact_duplicates(spark):
    first = _log_row(time_ms=100, is_like=0)
    second = _log_row(time_ms=100, is_like=1)
    frame = spark.createDataFrame([first, first, second])

    cleaned = clean_interactions(frame, "normal", "fixture")

    assert cleaned.count() == 2
    assert {row.is_like for row in cleaned.select("is_like").collect()} == {0, 1}
    assert {
        row.exposure_type
        for row in cleaned.select("exposure_type").distinct().collect()
    } == {"normal"}


def test_cleaning_rejects_invalid_event_timestamps(spark):
    frame = spark.createDataFrame([_log_row(time_ms=0)])

    with pytest.raises(ValueError, match="invalid identity, time, feedback"):
        clean_interactions(frame, "normal", "fixture")


def test_cleaning_rejects_nonbinary_feedback(spark):
    frame = spark.createDataFrame([_log_row(is_like=2)])

    with pytest.raises(ValueError, match="invalid identity, time, feedback"):
        clean_interactions(frame, "normal", "fixture")


def test_duration_features_handle_short_long_and_invalid_duration(spark):
    frame = spark.createDataFrame(
        [
            _log_row(video_id=1, duration_ms=5000, play_time_ms=5000, long_view=1),
            _log_row(video_id=2, duration_ms=20000, play_time_ms=18000, long_view=1),
            _log_row(video_id=3, duration_ms=20000, play_time_ms=7000, long_view=0),
            _log_row(video_id=4, duration_ms=0, play_time_ms=5000, long_view=0),
            _log_row(video_id=5, duration_ms=5000, play_time_ms=7500, long_view=1),
        ]
    )

    rows = {row.video_id: row for row in add_interaction_features(frame).collect()}

    assert rows[1].label_duration_engaged == 1
    assert rows[2].label_duration_engaged == 1
    assert rows[3].label_valid_play == 0
    assert rows[4].watch_ratio is None
    assert rows[4].label_duration_engaged is None
    assert rows[5].watch_ratio == 1.5
    assert rows[5].capped_watch_ratio == 1.0
    assert rows[5].label_long_view == 1


def test_history_excludes_same_timestamp_and_future_labels(spark):
    frame = spark.createDataFrame(
        [
            ("normal", 1, 10, 100, 1, 0.5),
            ("normal", 1, 10, 100, 0, 0.25),
            ("normal", 1, 10, 101, 0, 0.75),
            ("normal", 1, 10, 103, 1, 1.0),
            ("randomized", 1, 10, 101, 1, 1.0),
        ],
        [
            "exposure_type", "user_id", "video_id", "time_ms",
            "label_long_view", "watch_ratio",
        ],
    )

    rows = add_history_features(frame).collect()
    at_time = {
        (row.exposure_type, row.time_ms, row.label_long_view): row
        for row in rows
    }

    assert at_time[("normal", 100, 1)].user_history_count == 0
    assert at_time[("normal", 100, 0)].video_history_count == 0
    assert at_time[("normal", 101, 0)].user_history_count == 2
    assert at_time[("normal", 101, 0)].user_history_engagement_rate == 0.5
    assert at_time[("normal", 101, 0)].user_history_watch_ratio == 0.375
    assert at_time[("normal", 101, 0)].video_history_count == 2
    assert at_time[("normal", 103, 1)].user_history_engagement_rate == 1 / 3
    assert at_time[("randomized", 101, 1)].user_history_count == 0


def test_splits_are_chronological_and_shared_at_boundaries(spark):
    frame = spark.createDataFrame([(10,), (20,), (30,), (40,)], ["time_ms"])

    rows = {row.time_ms: row.split for row in assign_splits(frame, 20, 30).collect()}

    assert rows == {10: "train", 20: "train", 30: "validation", 40: "test"}


def test_video_features_derive_only_from_basic_metadata(spark):
    frame = spark.createDataFrame(
        [(1, 3, "NORMAL", "2022-04-01", "upload", 1, 12000, 720, 1280, 4, 2, "12,65")],
        [
            "video_id", "author_id", "video_type", "upload_dt", "upload_type", "visible_status",
            "video_duration", "server_width", "server_height", "music_id", "music_type", "tag",
        ],
    )

    row = build_video_features(frame).first()

    assert row.video_duration_seconds == 12.0
    assert row.aspect_ratio == 720 / 1280
    assert row.tag_count == 2


def test_user_snapshot_features_preserve_missing_values(spark):
    schema = StructType(
        [
            StructField("user_id", LongType(), False),
            StructField("follow_user_num", LongType(), True),
            StructField("fans_user_num", LongType(), True),
            StructField("user_active_degree", StringType(), True),
        ]
    )
    frame = spark.createDataFrame([(1, 4, None, "full_active")], schema)

    row = build_user_features(frame).first()

    assert row.fans_user_num is None
    assert row.fans_user_num_missing == 1
    assert row.follow_fan_ratio is None
