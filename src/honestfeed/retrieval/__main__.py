"""Train a sampled two-tower model and evaluate logged and FAISS retrieval."""

from __future__ import annotations

import argparse
import json
import math
import platform
from collections import defaultdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
import torch
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from sklearn.metrics import roc_auc_score
from torch import nn

from honestfeed.baselines.models import DEFAULT_K_VALUES, TARGET, _ranking_metrics
from honestfeed.retrieval.two_tower import (
    TwoTower,
    history_vector,
    resolve_device,
)

ROW_COLUMNS = (
    "user_id", "video_id", "time_ms", "date", "tab", "source_log",
    "label_duration_engaged",
    "user_history_count", "user_history_engagement_rate", "user_history_watch_ratio",
    "video_history_count", "video_history_engagement_rate", "video_history_watch_ratio",
)
USER_HISTORY_COLUMNS = (
    "user_history_count", "user_history_engagement_rate", "user_history_watch_ratio",
)
VIDEO_HISTORY_COLUMNS = (
    "video_history_count", "video_history_engagement_rate", "video_history_watch_ratio",
)


def _dense_features(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    columns = [
        f"{prefix}_history_count",
        f"{prefix}_history_engagement_rate",
        f"{prefix}_history_watch_ratio",
    ]
    values = frame[columns].fillna(0).to_numpy(dtype=np.float32, copy=True)
    values[:, 0] = np.log1p(np.maximum(values[:, 0], 0.0))
    values[:, 2] = np.clip(values[:, 2], 0.0, 10.0) / 10.0
    return values


def sample_training_rows(
    train: DataFrame,
    *,
    max_positive: int,
    negative_ratio: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    counts = {
        int(row[TARGET]): int(row["count"])
        for row in train.where(F.col(TARGET).isNotNull()).groupBy(TARGET).count().collect()
    }
    positives, negatives = counts.get(1, 0), counts.get(0, 0)
    if not positives or not negatives:
        raise ValueError("Normal training data must contain positive and negative interactions")
    positive_limit = min(max_positive, positives)
    negative_limit = min(negatives, positive_limit * negative_ratio)
    fractions = {
        1: positive_limit / positives,
        0: negative_limit / negatives,
    }
    sampled = (
        train.where(F.col(TARGET).isNotNull())
        .sampleBy(TARGET, fractions=fractions, seed=seed)
        .select(*ROW_COLUMNS)
        .toPandas()
    )
    sampled[TARGET] = sampled[TARGET].astype(np.int8)
    if sampled[TARGET].nunique() != 2:
        raise ValueError("Deterministic negative sampling produced a single-class sample")
    return sampled, {
        "available_positive_rows": positives,
        "available_negative_rows": negatives,
        "sampled_positive_rows": int(sampled[TARGET].sum()),
        "sampled_negative_rows": int(len(sampled) - sampled[TARGET].sum()),
        "negative_to_positive_ratio": negative_ratio,
        "sampling_seed": seed,
    }


def _item_features_as_of_train(train: DataFrame, video_count: int) -> np.ndarray:
    aggregates = (
        train.where(F.col(TARGET).isNotNull())
        .groupBy("video_id")
        .agg(
            F.count(F.lit(1)).alias("video_history_count"),
            F.avg(F.col(TARGET).cast("double")).alias("video_history_engagement_rate"),
            F.avg("watch_ratio").alias("video_history_watch_ratio"),
        )
        .toPandas()
    )
    features = np.zeros((video_count, 3), dtype=np.float32)
    if not aggregates.empty:
        ids = aggregates["video_id"].to_numpy(dtype=np.int64)
        if ids.min() < 0 or ids.max() >= video_count:
            raise ValueError("Video IDs are outside the contiguous catalog ID domain")
        features[ids] = _dense_features(aggregates, "video")
    return features


def _model_scores(model: TwoTower, frame: DataFrame, device: torch.device) -> dict[str, Any]:
    labels: list[int] = []
    scores: list[float] = []
    grouped: dict[tuple[int, int, int], list[tuple[float, int, int, int]]] = defaultdict(list)
    model.eval()
    batch: list[Any] = []
    with torch.inference_mode():
        for row in frame.select(*ROW_COLUMNS).toLocalIterator():
            batch.append(row)
            if len(batch) == 4096:
                _append_scores(
                    model, batch, device, labels, scores, grouped
                )
                batch = []
        if batch:
            _append_scores(model, batch, device, labels, scores, grouped)
    target = np.asarray(labels, dtype=np.int8)
    return {
        "impressions": int(target.size),
        "positive_impressions": int(target.sum()),
        "positive_rate": float(target.mean()) if target.size else None,
        "auc": float(roc_auc_score(target, scores)) if np.unique(target).size == 2 else None,
        "logged_candidate_ranking": _ranking_metrics(grouped, DEFAULT_K_VALUES),
    }


def _append_scores(
    model: TwoTower,
    rows: list[Any],
    device: torch.device,
    labels: list[int],
    scores: list[float],
    grouped: dict[tuple[int, int, int], list[tuple[float, int, int, int]]],
) -> None:
    user_ids = torch.tensor([int(row["user_id"]) for row in rows], dtype=torch.long, device=device)
    video_ids = torch.tensor(
        [int(row["video_id"]) for row in rows], dtype=torch.long, device=device
    )
    user_features = torch.as_tensor(
        np.asarray(
            [
                history_vector(*(row[name] for name in USER_HISTORY_COLUMNS))
                for row in rows
            ],
            dtype=np.float32,
        ),
        dtype=torch.float32,
        device=device,
    )
    video_features = torch.as_tensor(
        np.asarray(
            [
                history_vector(*(row[name] for name in VIDEO_HISTORY_COLUMNS))
                for row in rows
            ],
            dtype=np.float32,
        ),
        dtype=torch.float32,
        device=device,
    )
    logits = model(user_ids, video_ids, user_features, video_features).cpu().numpy()
    for row, raw_score in zip(rows, logits, strict=True):
        score = float(raw_score)
        label = int(row[TARGET])
        video_id = int(row["video_id"])
        key = (int(row["user_id"]), int(row["date"]), int(row["tab"]))
        labels.append(label)
        scores.append(score)
        grouped[key].append((score, label, video_id, int(row["time_ms"])))


def _catalog_vectors(
    model: TwoTower,
    catalog_features: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    model.eval()
    vectors: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, model.video_count, batch_size):
            end = min(start + batch_size, model.video_count)
            ids = torch.arange(start, end, dtype=torch.long, device=device)
            features = torch.as_tensor(catalog_features[start:end], device=device)
            vectors.append(model.encode_videos(ids, features).cpu().numpy())
    return np.concatenate(vectors).astype(np.float32, copy=False)


def _full_catalog_positive_recall(
    model: TwoTower,
    faiss_index: faiss.Index,
    frame: DataFrame,
    device: torch.device,
    k_values: tuple[int, ...] = (10, 50, 100),
    batch_size: int = 2048,
) -> dict[str, Any]:
    positives = frame.where(F.col(TARGET) == 1).select(*ROW_COLUMNS)
    total = positives.count()
    if not total:
        return {"queries": 0, "candidate_items": faiss_index.ntotal, "recall_ndcg": {}}
    hits = {k: 0 for k in k_values}
    ndcg = {k: 0.0 for k in k_values}
    model.eval()
    rows: list[Any] = []
    with torch.inference_mode():
        for row in positives.toLocalIterator():
            rows.append(row)
            if len(rows) == batch_size:
                _score_catalog_batch(model, rows, faiss_index, device, k_values, hits, ndcg)
                rows = []
        if rows:
            _score_catalog_batch(model, rows, faiss_index, device, k_values, hits, ndcg)
    return {
        "candidate_set": "all videos in the KuaiRand-Pure 7,583-item catalog",
        "queries": total,
        "candidate_items": faiss_index.ntotal,
        "relevance": "one observed positive item per eligible test interaction",
        "recall_ndcg": {
            str(k): {"recall": hits[k] / total, "ndcg": ndcg[k] / total}
            for k in k_values
        },
    }


@torch.inference_mode()
def _score_catalog_batch(
    model: TwoTower,
    rows: list[Any],
    index: faiss.Index,
    device: torch.device,
    k_values: tuple[int, ...],
    hits: dict[int, int],
    ndcg: dict[int, float],
) -> None:
    user_ids = torch.tensor([int(row["user_id"]) for row in rows], dtype=torch.long, device=device)
    features = torch.as_tensor(
        np.asarray(
            [
                history_vector(*(row[name] for name in USER_HISTORY_COLUMNS))
                for row in rows
            ],
            dtype=np.float32,
        ),
        dtype=torch.float32,
        device=device,
    )
    queries = (
        model.encode_users(user_ids, features)
        .cpu()
        .numpy()
        .astype(np.float32, copy=False)
    )
    retrieved = index.search(queries, max(k_values))[1]
    for row, candidates in zip(rows, retrieved, strict=True):
        target = int(row["video_id"])
        matches = np.flatnonzero(candidates == target)
        rank = int(matches[0]) + 1 if matches.size else None
        for k in k_values:
            if rank is not None and rank <= k:
                hits[k] += 1
                ndcg[k] += 1.0 / math.log2(rank + 1.0)


def train_and_evaluate(
    data_dir: Path,
    output_dir: Path,
    spark: SparkSession,
    *,
    max_positive: int = 30_000,
    negative_ratio: int = 4,
    epochs: int = 5,
    batch_size: int = 1024,
    seed: int = 42,
    requested_device: str = "auto",
    baseline_results_path: Path = Path("artifacts/baselines/evaluation.json"),
) -> dict[str, Any]:
    quality_path = data_dir / "data_quality_report.json"
    if not quality_path.is_file():
        raise FileNotFoundError(f"Run the data pipeline first; missing {quality_path}")
    if not baseline_results_path.is_file():
        raise FileNotFoundError(
            f"Run the baseline workflow first; missing {baseline_results_path}"
        )
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    baseline_results = json.loads(baseline_results_path.read_text(encoding="utf-8"))
    normal = spark.read.parquet(str(data_dir / "interactions" / "normal"))
    randomized = spark.read.parquet(str(data_dir / "interactions" / "randomized"))
    train = normal.where(F.col("split") == "train")
    sampled, sampling = sample_training_rows(
        train, max_positive=max_positive, negative_ratio=negative_ratio, seed=seed
    )
    user_features = _dense_features(sampled, "user")
    video_features = _dense_features(sampled, "video")
    user_ids_np = sampled["user_id"].to_numpy(dtype=np.int64)
    video_ids_np = sampled["video_id"].to_numpy(dtype=np.int64)
    labels_np = sampled[TARGET].to_numpy(dtype=np.float32)
    users = spark.read.parquet(str(data_dir / "user_features"))
    videos = spark.read.parquet(str(data_dir / "video_features"))
    user_count = int(users.agg(F.max("user_id")).first()[0]) + 1
    video_count = int(videos.agg(F.max("video_id")).first()[0]) + 1
    if user_ids_np.min() < 0 or user_ids_np.max() >= user_count:
        raise ValueError("User IDs are outside the contiguous user ID domain")
    if video_ids_np.min() < 0 or video_ids_np.max() >= video_count:
        raise ValueError("Video IDs are outside the contiguous video ID domain")

    device = resolve_device(requested_device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = TwoTower(user_count, video_count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(sampled))
        epoch_loss = 0.0
        seen = 0
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch_users = torch.as_tensor(user_ids_np[indices], dtype=torch.long, device=device)
            batch_videos = torch.as_tensor(video_ids_np[indices], dtype=torch.long, device=device)
            batch_user_features = torch.as_tensor(user_features[indices], device=device)
            batch_video_features = torch.as_tensor(video_features[indices], device=device)
            targets = torch.as_tensor(labels_np[indices], device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_users, batch_videos, batch_user_features, batch_video_features)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu()) * len(indices)
            seen += len(indices)
        losses.append(epoch_loss / seen)

    catalog_features = _item_features_as_of_train(train, video_count)
    catalog_vectors = _catalog_vectors(model, catalog_features, device)
    index = faiss.IndexFlatIP(model.embedding_dim)
    index.add(catalog_vectors)
    if index.ntotal != video_count:
        raise RuntimeError("FAISS index does not cover every catalog video")

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
            "user_count": user_count,
            "video_count": video_count,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": model.hidden_dim,
            "seed": seed,
            "target": TARGET,
            "feature_definition": (
                "entity IDs plus strictly prior entity count, engagement rate, "
                "and watch ratio"
            ),
            "device": str(device),
        },
        output_dir / "two_tower.pt",
    )
    faiss.write_index(index, str(output_dir / "videos.faiss"))
    catalog_metadata = {
        "index_type": "IndexFlatIP",
        "similarity": (
            "inner product over L2-normalized tower vectors (cosine similarity)"
        ),
        "video_ids": list(range(video_count)),
        "video_features_as_of": "normal exposure train split only",
        "catalog_vectors": int(index.ntotal),
        "dimension": int(index.d),
    }
    (output_dir / "catalog.json").write_text(
        json.dumps(catalog_metadata, indent=2) + "\n", encoding="utf-8"
    )

    holdouts: dict[str, Any] = {}
    baseline_holdouts = baseline_results["evaluation"]["holdouts"]
    for exposure, source in (("normal", normal), ("randomized", randomized)):
        test = source.where((F.col("split") == "test") & F.col(TARGET).isNotNull())
        pair_metrics = _model_scores(model, test, device)
        catalog_metrics = _full_catalog_positive_recall(model, index, test, device)
        holdouts[exposure] = {
            "test_exposure": exposure,
            "impression_metrics": pair_metrics,
            "full_catalog_faiss_metrics": catalog_metrics,
            "baselines_on_same_logged_candidate_set": {
                name: {
                    "auc": value["auc"],
                    "impressions": value["impressions"],
                    "positive_rate": value["positive_rate"],
                    "logged_candidate_ranking": {
                        "candidate_set": value["candidate_set"],
                        "query_groups": value["query_groups"],
                        "multi_candidate_groups": value["multi_candidate_groups"],
                        "positive_multi_candidate_groups": value["positive_multi_candidate_groups"],
                        "recall_ndcg": value["recall_ndcg"],
                    },
                }
                for name, value in baseline_holdouts[exposure]["metrics"].items()
            },
        }

    results = {
        "dataset": "KuaiRand-Pure",
        "model": "two-tower dot-product retrieval",
        "target": "label_duration_engaged",
        "training": {
            "exposure": "normal only",
            "split": "train only",
            "negative_sampling": (
                "Sample observed non-engaged normal training impressions; "
                "no synthetic future/unexposed negatives"
            ),
            **sampling,
            "epochs": epochs,
            "batch_size": batch_size,
            "epoch_mean_bce_loss": losses,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": model.hidden_dim,
            "device": str(device),
            "seed": seed,
        },
        "features": {
            "user_tower": [
                "user_id embedding", "log1p prior user event count",
                "prior engagement rate", "clipped prior watch ratio",
            ],
            "video_tower": [
                "video_id embedding", "log1p prior video event count",
                "prior engagement rate", "clipped prior watch ratio",
            ],
            "training_history": (
                "Per-event strictly prior windows from the normal-exposure pipeline"
            ),
            "faiss_item_history": (
                "Aggregate normal training interactions only; frozen at the training cutoff"
            ),
            "excluded": [
                "same-interaction labels", "monthly video statistics",
                "undated user/video snapshots",
            ],
        },
        "data_split": {
            "timestamp_cutoffs_ms": quality["timestamp_cutoffs_ms"],
            "timestamp_cutoff_utc_dates": quality["timestamp_cutoff_utc_dates"],
            "all_row_counts": quality["output_split_rows"],
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "faiss": faiss.__version__,
            "pyspark": spark.version,
        },
        "holdouts": holdouts,
        "limitations": [
            (
                "Training negatives are logged non-engaged impressions, not verified "
                "dislikes or all unobserved catalog items."
            ),
            (
                "Logged-bucket metrics match Phase 3 baseline candidate groups, "
                "but groups are not true request slates."
            ),
            (
                "Full-catalog metrics use one observed positive per query against "
                "the 7,583-item FAISS catalog; no slate or propensity correction exists."
            ),
            (
                "Exposure groups differ in policy and class balance; metric gaps "
                "are descriptive, not causal."
            ),
            (
                "FAISS indexes item representations; query vectors use prior user "
                "history available at interaction time."
            ),
        ],
        "artifacts": {
            "checkpoint": "two_tower.pt",
            "faiss_index": "videos.faiss",
            "catalog_metadata": "catalog.json",
        },
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--baseline-results",
        type=Path,
        default=Path("artifacts/baselines/evaluation.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/retrieval"))
    parser.add_argument("--max-positive", type=int, default=30_000)
    parser.add_argument("--negative-ratio", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.master(args.master)
        .appName("honestfeed-two-tower-retrieval")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.default.parallelism", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        results = train_and_evaluate(
            args.data_dir,
            args.output_dir,
            spark,
            max_positive=args.max_positive,
            negative_ratio=args.negative_ratio,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            requested_device=args.device,
            baseline_results_path=args.baseline_results,
        )
        print(json.dumps(results["holdouts"], indent=2))
        print(f"\nSaved checkpoint, FAISS index, and metrics to {args.output_dir}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
