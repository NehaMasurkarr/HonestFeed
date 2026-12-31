"""Write the user and video state the API needs, as of the training cutoff."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from honestfeed.baselines.models import TARGET


def export_state(data_dir: Path, output: Path, spark: SparkSession) -> dict[str, int]:
    train = spark.read.parquet(str(data_dir / "interactions" / "normal")).where("split = 'train'")
    users = spark.read.parquet(str(data_dir / "user_features"))
    videos = (
        spark.read.parquet(str(data_dir / "video_features"))
        .select("video_id", "video_duration_seconds")
        .toPandas()
        .sort_values("video_id")
    )
    user_count = int(users.agg(F.max("user_id")).first()[0]) + 1

    # Same definitions as the pipeline's history windows, taken at the cutoff.
    history = (
        train.groupBy("user_id")
        .agg(
            F.count(F.lit(1)).alias("events"),
            F.sum("label_long_view").alias("engaged"),
            F.count("watch_ratio").alias("ratio_events"),
            F.sum("watch_ratio").alias("ratio_sum"),
        )
        .toPandas()
        .fillna(0)
    )
    user_state = np.zeros((user_count, 4), dtype=np.float64)
    user_state[history["user_id"]] = history[["events", "engaged", "ratio_events", "ratio_sum"]]

    seen = (
        train.select("user_id", "video_id").distinct().orderBy("user_id", "video_id").toPandas()
    )
    offsets = np.r_[0, np.cumsum(np.bincount(seen["user_id"], minlength=user_count))]

    engaged = train.where(F.col(TARGET) == 1).groupBy("video_id").count().toPandas()
    engaged_count = np.zeros(len(videos), dtype=np.int64)
    engaged_count[engaged["video_id"]] = engaged["count"]

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        user_state=user_state,
        seen_offsets=offsets,
        seen_videos=seen["video_id"].to_numpy(dtype=np.int32),
        popular_videos=np.argsort(-engaged_count, kind="stable").astype(np.int32),
        video_seconds=videos["video_duration_seconds"].to_numpy(dtype=np.float32),
    )
    return {"users": user_count, "videos": len(videos), "seen_pairs": len(seen)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/serving/state.npz"))
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()
    spark = SparkSession.builder.master(args.master).appName("honestfeed-export").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        print(export_state(args.data_dir, args.output, spark))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
