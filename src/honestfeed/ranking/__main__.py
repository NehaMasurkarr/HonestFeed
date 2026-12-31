"""Tune retrieval on validation and train/evaluate the multi-task ranker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyspark.sql import SparkSession

from honestfeed.ranking.training import run_phase5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ranking"))
    parser.add_argument(
        "--retriever-checkpoint", type=Path, default=Path("artifacts/retrieval/two_tower.pt")
    )
    parser.add_argument(
        "--retriever-index", type=Path, default=Path("artifacts/retrieval/videos.faiss")
    )
    parser.add_argument(
        "--baseline-report", type=Path, default=Path("artifacts/baselines/evaluation.json")
    )
    parser.add_argument(
        "--retrieval-report", type=Path, default=Path("artifacts/retrieval/evaluation.json")
    )
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retrieval-grid", type=int, nargs="+", default=[30_000, 90_000, 220_000])
    parser.add_argument("--retrieval-epochs", type=int, default=5)
    parser.add_argument("--ranking-rows", type=int, default=1_500_000)
    parser.add_argument("--ranking-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.master(args.master)
        .appName("honestfeed-multitask-ranking")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.default.parallelism", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        results = run_phase5(
            args.data_dir,
            args.output_dir,
            spark,
            device_name=args.device,
            seed=args.seed,
            retrieval_positive_targets=tuple(args.retrieval_grid),
            retrieval_epochs=args.retrieval_epochs,
            ranking_rows=args.ranking_rows,
            ranking_epochs=args.ranking_epochs,
            batch_size=args.batch_size,
            phase4_checkpoint=args.retriever_checkpoint,
            phase4_index=args.retriever_index,
            baseline_report=args.baseline_report,
            phase4_report=args.retrieval_report,
        )
        summary = {
            "retrieval_tuning": results["retrieval_tuning"],
            "holdouts": results["holdouts"],
        }
        print(json.dumps(summary, indent=2))
        print(f"\nSaved ranking and retrieval artifacts to {args.output_dir}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
