"""Training, validation, evaluation, and candidate reranking for the ranker."""

from __future__ import annotations

import json
import platform
from collections import defaultdict
from itertools import islice
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
import pyspark
import sklearn
import torch
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from torch import nn

from honestfeed.baselines.models import DEFAULT_K_VALUES, TARGET, _ranking_metrics
from honestfeed.ranking.multitask import (
    MultiTaskRanker,
    blend_scores,
    context_id_array,
    dense_feature_array,
    duration_aware_watch_target,
    predicted_watch_seconds,
)
from honestfeed.retrieval.__main__ import _full_catalog_positive_recall
from honestfeed.retrieval.tuning import save_selected_retriever, tune_retriever
from honestfeed.retrieval.two_tower import history_vector, resolve_device

RANK_COLUMNS = (
    "user_id",
    "video_id",
    "time_ms",
    "date",
    "tab",
    "event_hour",
    "duration_ms",
    "label_watch_time_ms",
    "label_is_like",
    "label_duration_engaged",
    "user_history_count",
    "user_history_engagement_rate",
    "user_history_watch_ratio",
    "video_history_count",
    "video_history_engagement_rate",
    "video_history_watch_ratio",
)
# Weight on 10 * cosine similarity when blending retrieval into the final score.
RETRIEVAL_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
# Likes are rare, so their weighted loss is noisy and is scaled down.
LIKE_LOSS_WEIGHT = 0.2
USER_HISTORY_COLUMNS = (
    "user_history_count",
    "user_history_engagement_rate",
    "user_history_watch_ratio",
)


def _rank_sample(train: DataFrame, max_rows: int, seed: int) -> tuple[pd.DataFrame, dict[str, int]]:
    eligible = train.where(F.col("label_is_like").isNotNull())
    available = eligible.count()
    if not available:
        raise ValueError("Normal training split has no labeled interactions")
    fraction = min(1.0, max_rows / available)
    sampled = eligible.sample(False, fraction, seed).select(*RANK_COLUMNS).toPandas()
    if sampled.empty or sampled["label_is_like"].nunique() < 2:
        raise ValueError("Multi-task training sample must contain both like classes")
    return sampled, {"available_rows": available, "sampled_rows": len(sampled), "seed": seed}


def _targets(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    duration = frame["duration_ms"].fillna(0).to_numpy(dtype=np.float32)
    watch = frame["label_watch_time_ms"].fillna(0).to_numpy(dtype=np.float32)
    watch_target, watch_mask = duration_aware_watch_target(watch, duration)
    long_values = frame[TARGET].to_numpy(dtype=np.float32, na_value=np.nan)
    long_mask = np.isfinite(long_values)
    long_values = np.nan_to_num(long_values, nan=0.0)
    return {
        "watch": watch_target,
        "watch_mask": watch_mask,
        "like": frame["label_is_like"].fillna(0).to_numpy(dtype=np.float32),
        "long_view": long_values.astype(np.float32, copy=False),
        "long_view_mask": long_mask,
        "duration_ms": duration,
        "play_time_ms": watch,
    }


def _predict(
    model: MultiTaskRanker,
    frame: pd.DataFrame,
    device: torch.device,
    *,
    batch_size: int = 8192,
) -> dict[str, np.ndarray]:
    user_ids = frame["user_id"].to_numpy(dtype=np.int64)
    video_ids = frame["video_id"].to_numpy(dtype=np.int64)
    dense = dense_feature_array(frame)
    context = context_id_array(frame)
    outputs: dict[str, list[np.ndarray]] = {
        "watch_log_ratio": [],
        "like_logit": [],
        "long_view_logit": [],
    }
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            end = min(start + batch_size, len(frame))
            users = torch.as_tensor(user_ids[start:end], dtype=torch.long, device=device)
            videos = torch.as_tensor(video_ids[start:end], dtype=torch.long, device=device)
            features = torch.as_tensor(dense[start:end], dtype=torch.float32, device=device)
            context_ids = torch.as_tensor(context[start:end], device=device)
            prediction = model(users, videos, features, context_ids)
            for name in outputs:
                outputs[name].append(prediction[name].detach().cpu().numpy())
    return {name: np.concatenate(values) for name, values in outputs.items()}


def _grouped_long_view_scores(
    frame: pd.DataFrame, scores: np.ndarray
) -> dict[tuple[int, int, int], list[tuple[float, int, int, int]]]:
    groups: dict[tuple[int, int, int], list[tuple[float, int, int, int]]] = defaultdict(list)
    labels = frame[TARGET].to_numpy(dtype=np.float32, na_value=np.nan)
    for index, row in enumerate(frame.itertuples(index=False)):
        label = labels[index]
        if not np.isfinite(label):
            continue
        key = (int(row.user_id), int(row.date), int(row.tab))
        groups[key].append((float(scores[index]), int(label), int(row.video_id), int(row.time_ms)))
    return groups


def evaluate_ranker_frame(
    model: MultiTaskRanker,
    frame: pd.DataFrame,
    device: torch.device,
    *,
    training_watch_ratio_mean: float,
) -> dict[str, Any]:
    prediction = _predict(model, frame, device)
    targets = _targets(frame)
    like_labels = targets["like"].astype(np.int8)
    long_mask = targets["long_view_mask"]
    watch_mask = targets["watch_mask"]
    long_labels = targets["long_view"][long_mask].astype(np.int8)
    watch_prediction_seconds = predicted_watch_seconds(
        prediction["watch_log_ratio"], targets["duration_ms"]
    )
    watch_actual_seconds = targets["play_time_ms"] / 1000.0
    duration_seconds = targets["duration_ms"] / 1000.0
    watch_baseline_seconds = duration_seconds * training_watch_ratio_mean
    groups = _grouped_long_view_scores(frame, prediction["long_view_logit"])
    return {
        "impressions": len(frame),
        "like": {
            "positives": int(like_labels.sum()),
            "positive_rate": float(like_labels.mean()),
            "auc": (
                float(roc_auc_score(like_labels, prediction["like_logit"]))
                if np.unique(like_labels).size == 2
                else None
            ),
        },
        "long_view": {
            "valid_duration_impressions": int(long_mask.sum()),
            "positives": int(long_labels.sum()),
            "positive_rate": float(long_labels.mean()) if long_labels.size else None,
            "auc": (
                float(roc_auc_score(long_labels, prediction["long_view_logit"][long_mask]))
                if np.unique(long_labels).size == 2
                else None
            ),
            "logged_candidate_ranking": _ranking_metrics(groups, DEFAULT_K_VALUES),
        },
        "watch_time": {
            "valid_duration_impressions": int(watch_mask.sum()),
            "target": "log1p(min(play_time_ms / duration_ms, 3.0)); report MAE in seconds",
            "mae_seconds": float(
                mean_absolute_error(
                    watch_actual_seconds[watch_mask], watch_prediction_seconds[watch_mask]
                )
            ),
            "rmse_seconds": float(
                np.sqrt(
                    mean_squared_error(
                        watch_actual_seconds[watch_mask],
                        watch_prediction_seconds[watch_mask],
                    )
                )
            ),
            "duration_scaled_mean_ratio_baseline_mae_seconds": float(
                mean_absolute_error(
                    watch_actual_seconds[watch_mask], watch_baseline_seconds[watch_mask]
                )
            ),
            "predicted_ratio_cap": 3.0,
        },
    }


def _epoch_loss(
    prediction: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    like_pos_weight: torch.Tensor,
    long_pos_weight: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    watch_mask = batch["watch_mask"]
    long_mask = batch["long_view_mask"]
    watch_loss = nn.functional.smooth_l1_loss(
        prediction["watch_log_ratio"][watch_mask], batch["watch"][watch_mask], reduction="sum"
    ) / watch_mask.sum().clamp_min(1)
    like_loss = nn.functional.binary_cross_entropy_with_logits(
        prediction["like_logit"], batch["like"], pos_weight=like_pos_weight
    )
    long_loss = nn.functional.binary_cross_entropy_with_logits(
        prediction["long_view_logit"][long_mask],
        batch["long_view"][long_mask],
        pos_weight=long_pos_weight,
        reduction="sum",
    ) / long_mask.sum().clamp_min(1)
    total = watch_loss + LIKE_LOSS_WEIGHT * like_loss + long_loss
    return total, {
        "watch_smooth_l1": float(watch_loss.detach().cpu()),
        "like_bce_weighted": float(like_loss.detach().cpu()),
        "long_view_bce_weighted": float(long_loss.detach().cpu()),
    }


def _tensor_data(
    frame: pd.DataFrame, device: torch.device
) -> tuple[dict[str, torch.Tensor], float, float, np.ndarray]:
    target = _targets(frame)
    data = {
        "user_ids": torch.as_tensor(
            frame["user_id"].to_numpy(dtype=np.int64), dtype=torch.long, device=device
        ),
        "video_ids": torch.as_tensor(
            frame["video_id"].to_numpy(dtype=np.int64), dtype=torch.long, device=device
        ),
        "features": torch.as_tensor(dense_feature_array(frame), device=device),
        "context_ids": torch.as_tensor(context_id_array(frame), device=device),
        "watch": torch.as_tensor(target["watch"], device=device),
        "watch_mask": torch.as_tensor(target["watch_mask"], device=device),
        "like": torch.as_tensor(target["like"], device=device),
        "long_view": torch.as_tensor(target["long_view"], device=device),
        "long_view_mask": torch.as_tensor(target["long_view_mask"], device=device),
    }

    def pos_weight(values: np.ndarray) -> float:
        return float((len(values) - values.sum()) / max(values.sum(), 1.0))

    return (
        data,
        pos_weight(target["like"]),
        pos_weight(target["long_view"][target["long_view_mask"]]),
        target["watch"][target["watch_mask"]],
    )


def fit_ranker(
    train: DataFrame,
    validation: DataFrame,
    user_count: int,
    video_count: int,
    *,
    max_train_rows: int = 1_500_000,
    epochs: int = 4,
    batch_size: int = 4096,
    seed: int = 42,
    device_name: str = "auto",
) -> tuple[MultiTaskRanker, torch.device, dict[str, Any], float]:
    sampled, sample_info = _rank_sample(train, max_train_rows, seed)
    validation_rows = validation.where(
        F.col(TARGET).isNotNull() | F.col("label_is_like").isNotNull()
    )
    validation_frame = validation_rows.select(*RANK_COLUMNS).toPandas()
    device = resolve_device(device_name)
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_data, like_weight, long_weight, watch_targets = _tensor_data(sampled, device)
    like_pos_weight = torch.tensor(like_weight, dtype=torch.float32, device=device)
    long_pos_weight = torch.tensor(long_weight, dtype=torch.float32, device=device)
    mean_watch_ratio = float(np.expm1(watch_targets).mean()) if watch_targets.size else 0.0

    model = MultiTaskRanker(user_count, video_count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    rng = np.random.default_rng(seed)
    best_state: dict[str, torch.Tensor] | None = None
    best_score = -1.0
    best_epoch = 0
    epoch_history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(sampled))
        total = 0.0
        seen = 0
        for start in range(0, len(order), batch_size):
            indices = torch.as_tensor(order[start : start + batch_size], device=device)
            batch = {name: value[indices] for name, value in train_data.items()}
            optimizer.zero_grad(set_to_none=True)
            predictions = model(
                batch["user_ids"], batch["video_ids"], batch["features"], batch["context_ids"]
            )
            loss, _ = _epoch_loss(predictions, batch, like_pos_weight, long_pos_weight)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total += float(loss.detach().cpu()) * len(indices)
            seen += len(indices)
        validation_scores = evaluate_ranker_frame(
            model, validation_frame, device, training_watch_ratio_mean=mean_watch_ratio
        )
        ndcg = validation_scores["long_view"]["logged_candidate_ranking"]
        ndcg = ndcg["recall_ndcg"]["10"]["ndcg"]
        score = float(ndcg or 0.0)
        epoch_history.append(
            {
                "epoch": epoch,
                "train_mean_loss": total / seen,
                "validation_long_view_auc": validation_scores["long_view"]["auc"],
                "validation_long_view_ndcg_at_10": score,
            }
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("No validation-selected ranking checkpoint was produced")
    model.load_state_dict(best_state)
    model.to(device).eval()
    return (
        model,
        device,
        {
            "sample": sample_info,
            "epochs_requested": epochs,
            "best_epoch": best_epoch,
            "checkpoint_selection": "normal validation logged-candidate long-view NDCG@10",
            "validation_history": epoch_history,
            "positive_weights": {"like": like_weight, "long_view": long_weight},
            "watch_ratio_target_mean": mean_watch_ratio,
            "watch_target": "log1p(min(play_time_ms / duration_ms, 3.0))",
        },
        mean_watch_ratio,
    )


def build_catalog_rank_features(train: DataFrame, video_count: int) -> dict[str, np.ndarray]:
    grouped = (
        train.where(F.col(TARGET).isNotNull())
        .groupBy("video_id")
        .agg(
            F.count(F.lit(1)).alias("video_history_count"),
            F.avg(F.col("label_long_view").cast("double")).alias("video_history_engagement_rate"),
            F.avg("watch_ratio").alias("video_history_watch_ratio"),
            F.avg("duration_ms").alias("duration_ms"),
        )
        .toPandas()
    )
    global_duration = float(grouped["duration_ms"].mean()) if not grouped.empty else 0.0
    histories = np.zeros((video_count, 3), dtype=np.float32)
    durations = np.full(video_count, global_duration, dtype=np.float32)
    if not grouped.empty:
        ids = grouped["video_id"].to_numpy(dtype=np.int64)
        histories[ids, 0] = np.maximum(
            grouped["video_history_count"].fillna(0).to_numpy(dtype=np.float32), 0.0
        )
        histories[ids, 1] = np.nan_to_num(
            grouped["video_history_engagement_rate"].to_numpy(dtype=np.float32)
        )
        histories[ids, 2] = np.clip(
            np.nan_to_num(grouped["video_history_watch_ratio"].to_numpy(dtype=np.float32)),
            0.0,
            10.0,
        )
        durations[ids] = grouped["duration_ms"].fillna(global_duration).to_numpy(dtype=np.float32)
    return {"history": histories, "duration_ms": durations}


def rerank_faiss_positive_queries(
    model: MultiTaskRanker,
    retriever: Any,
    index: faiss.Index,
    catalog_features: dict[str, np.ndarray],
    positive_rows: DataFrame,
    device: torch.device,
    *,
    retrieve_k: int = 100,
    batch_size: int = 128,
    retrieval_weight: float = 0.0,
) -> dict[str, Any]:
    retrieve_k = min(retrieve_k, index.ntotal)
    rows = positive_rows.where(F.col(TARGET) == 1).select(
        "user_id", "video_id", "tab", "event_hour", *USER_HISTORY_COLUMNS
    )
    total = rows.count()
    if not total:
        return {"positive_queries": 0, "faiss_recall_at_100": None}
    retrieved_positive = 0
    post_rerank_top10 = 0
    conditional_ranks: list[int] = []
    pending: list[Any] = []
    model.eval()
    retriever.eval()
    with torch.inference_mode():
        for row in rows.toLocalIterator():
            pending.append(row)
            if len(pending) == batch_size:
                metrics = _rerank_batch(
                    model,
                    retriever,
                    index,
                    catalog_features,
                    pending,
                    device,
                    retrieve_k,
                    retrieval_weight,
                )
                retrieved_positive += metrics[0]
                post_rerank_top10 += metrics[1]
                conditional_ranks.extend(metrics[2])
                pending = []
        if pending:
            metrics = _rerank_batch(
                model,
                retriever,
                index,
                catalog_features,
                pending,
                device,
                retrieve_k,
                retrieval_weight,
            )
            retrieved_positive += metrics[0]
            post_rerank_top10 += metrics[1]
            conditional_ranks.extend(metrics[2])
    return {
        "candidate_generation": f"FAISS top {retrieve_k}, reranked by blended score",
        "retrieval_weight": retrieval_weight,
        "positive_queries": total,
        "faiss_positive_recall_at_100": retrieved_positive / total,
        "positive_targets_found": retrieved_positive,
        "reranked_recall_at_10": post_rerank_top10 / total,
        "reranker_top10_hits_conditional_on_retrieval": post_rerank_top10,
        "reranker_top10_rate_conditional_on_retrieval": (
            post_rerank_top10 / retrieved_positive if retrieved_positive else None
        ),
        "reranked_positive_target_median_rank_conditional_on_retrieval": (
            float(np.median(conditional_ranks)) if conditional_ranks else None
        ),
        "interpretation": (
            "The conditional rerank statistic is diagnostic only: labels are unknown "
            "for the other FAISS candidates and this is not a full-slate NDCG."
        ),
    }


def _rerank_batch(
    model: MultiTaskRanker,
    retriever: Any,
    index: faiss.Index,
    catalog_features: dict[str, np.ndarray],
    rows: list[Any],
    device: torch.device,
    retrieve_k: int,
    retrieval_weight: float = 0.0,
) -> tuple[int, int, list[int]]:
    user_ids = torch.as_tensor(
        [int(row["user_id"]) for row in rows], dtype=torch.long, device=device
    )
    user_history = torch.as_tensor(
        np.asarray(
            [history_vector(*(row[name] for name in USER_HISTORY_COLUMNS)) for row in rows],
            dtype=np.float32,
        ),
        device=device,
    )
    query_vectors = retriever.encode_users(user_ids, user_history).cpu().numpy().astype(np.float32)
    similarity, video_ids = index.search(query_vectors, retrieve_k)
    flat_ids = video_ids.reshape(-1)
    query_users = np.repeat(np.asarray([int(row["user_id"]) for row in rows]), retrieve_k)
    item_history = catalog_features["history"][flat_ids]
    contexts = pd.DataFrame(
        {
            "user_history_count": np.repeat(
                np.asarray([row["user_history_count"] or 0.0 for row in rows]), retrieve_k
            ),
            "user_history_engagement_rate": np.repeat(
                np.asarray([row["user_history_engagement_rate"] or 0.0 for row in rows]),
                retrieve_k,
            ),
            "user_history_watch_ratio": np.repeat(
                np.asarray([row["user_history_watch_ratio"] or 0.0 for row in rows]),
                retrieve_k,
            ),
            "video_history_count": item_history[:, 0],
            "video_history_engagement_rate": item_history[:, 1],
            "video_history_watch_ratio": item_history[:, 2],
            "duration_ms": catalog_features["duration_ms"][flat_ids],
            "tab": np.repeat(np.asarray([row["tab"] for row in rows]), retrieve_k),
            "event_hour": np.repeat(np.asarray([row["event_hour"] for row in rows]), retrieve_k),
        }
    )
    dense = torch.as_tensor(dense_feature_array(contexts), device=device)
    context_ids = torch.as_tensor(context_id_array(contexts), device=device)
    model_users = torch.as_tensor(query_users, dtype=torch.long, device=device)
    model_videos = torch.as_tensor(flat_ids, dtype=torch.long, device=device)
    scores = model(model_users, model_videos, dense, context_ids)["long_view_logit"].cpu().numpy()
    scores = blend_scores(scores.reshape(len(rows), retrieve_k), similarity, retrieval_weight)
    found = 0
    top10 = 0
    reranked_ranks = []
    for idx, row in enumerate(rows):
        target = int(row["video_id"])
        positions = np.flatnonzero(video_ids[idx] == target)
        if not positions.size:
            continue
        found += 1
        ranking = np.lexsort((video_ids[idx], -scores[idx]))
        target_rank = int(np.flatnonzero(ranking == positions[0])[0]) + 1
        reranked_ranks.append(target_rank)
        if target_rank <= 10:
            top10 += 1
    return found, top10, reranked_ranks


def _row_batches(frame: DataFrame, size: int = 20000):
    rows = frame.toLocalIterator()
    while batch := list(islice(rows, size)):
        yield batch


def run_phase5(
    data_dir: Path,
    output_dir: Path,
    spark: SparkSession,
    *,
    device_name: str = "auto",
    seed: int = 42,
    retrieval_positive_targets: tuple[int, ...] = (30_000, 90_000, 220_000),
    retrieval_epochs: int = 5,
    ranking_rows: int = 1_500_000,
    ranking_epochs: int = 4,
    batch_size: int = 4096,
    phase4_checkpoint: Path = Path("artifacts/retrieval/two_tower.pt"),
    phase4_index: Path = Path("artifacts/retrieval/videos.faiss"),
    baseline_report: Path = Path("artifacts/baselines/evaluation.json"),
    phase4_report: Path = Path("artifacts/retrieval/evaluation.json"),
) -> dict[str, Any]:
    quality_path = data_dir / "data_quality_report.json"
    required = (quality_path, phase4_checkpoint, phase4_index, baseline_report, phase4_report)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required previous-phase output is missing: {path}")
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    normal = spark.read.parquet(str(data_dir / "interactions" / "normal"))
    randomized = spark.read.parquet(str(data_dir / "interactions" / "randomized"))
    train = normal.where(F.col("split") == "train")
    validation = normal.where((F.col("split") == "validation") & F.col(TARGET).isNotNull())
    users = spark.read.parquet(str(data_dir / "user_features"))
    videos = spark.read.parquet(str(data_dir / "video_features"))
    user_count = int(users.agg(F.max("user_id")).first()[0]) + 1
    video_count = int(videos.agg(F.max("video_id")).first()[0]) + 1
    device = resolve_device(device_name)

    print("Selecting the retriever on normal validation positives only...", flush=True)
    retriever, index, selected_item_features, tuning = tune_retriever(
        train,
        validation,
        user_count,
        video_count,
        checkpoint_path=phase4_checkpoint,
        index_path=phase4_index,
        device_name=str(device),
        positive_targets=retrieval_positive_targets,
        epochs=retrieval_epochs,
        batch_size=min(batch_size, 1024),
        seed=seed,
    )
    save_selected_retriever(
        retriever,
        index,
        selected_item_features,
        output_dir,
        tuning,
        seed=seed,
    )

    print("Training the multi-task ranker on normal training interactions...", flush=True)
    model, rank_device, fit_info, train_watch_mean = fit_ranker(
        train,
        validation,
        user_count,
        video_count,
        max_train_rows=ranking_rows,
        epochs=ranking_epochs,
        batch_size=batch_size,
        seed=seed,
        device_name=str(device),
    )
    catalog_rank_features = build_catalog_rank_features(train, video_count)
    blend_trials = {
        weight: rerank_faiss_positive_queries(
            model,
            retriever,
            index,
            catalog_rank_features,
            validation,
            rank_device,
            retrieval_weight=weight,
        )["reranked_recall_at_10"]
        for weight in RETRIEVAL_WEIGHTS
    }
    retrieval_weight = max(blend_trials, key=blend_trials.get)
    print(f"Blend weight {retrieval_weight}: {blend_trials}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
            "user_count": user_count,
            "video_count": video_count,
            "embedding_dim": model.embedding_dim,
            "shared_dim": model.shared_dim,
            "seed": seed,
            "tasks": ["duration_aware_watch_time", "like", "duration_engaged_long_view"],
            "catalog_features": {k: torch.from_numpy(v) for k, v in catalog_rank_features.items()},
            "positive_weights": fit_info["positive_weights"],
            "retrieval_weight": retrieval_weight,
            "selected_retriever": tuning["selected_trial"],
        },
        output_dir / "ranker.pt",
    )

    previous_retrieval = json.loads(phase4_report.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_report.read_text(encoding="utf-8"))
    for report in (previous_retrieval, baseline):
        if report["data_split"]["timestamp_cutoffs_ms"] != quality["timestamp_cutoffs_ms"]:
            raise ValueError("Baseline cutoffs differ from the processed data")
    holdouts: dict[str, Any] = {}
    print("Evaluating selected models on normal and randomized test splits...", flush=True)
    for exposure, source in (("normal", normal), ("randomized", randomized)):
        test = source.where(F.col("split") == "test")
        test_frame = pd.concat(
            (
                pd.DataFrame.from_records(chunk, columns=RANK_COLUMNS)
                for chunk in _row_batches(test.select(*RANK_COLUMNS))
            ),
            ignore_index=True,
        )
        rank_metrics = evaluate_ranker_frame(
            model, test_frame, rank_device, training_watch_ratio_mean=train_watch_mean
        )
        retrieval_test = test.where(F.col(TARGET).isNotNull())
        retrieval_metrics = _full_catalog_positive_recall(
            retriever, index, retrieval_test, rank_device
        )
        reranked = rerank_faiss_positive_queries(
            model,
            retriever,
            index,
            catalog_rank_features,
            retrieval_test,
            rank_device,
            retrieval_weight=retrieval_weight,
        )
        baseline_metrics = baseline["evaluation"]["holdouts"][exposure]["metrics"]
        previous_pair_metrics = previous_retrieval["holdouts"][exposure]["impression_metrics"]
        holdouts[exposure] = {
            "test_exposure": exposure,
            "multi_task_ranker": rank_metrics,
            "phase4_full_catalog": previous_retrieval["holdouts"][exposure][
                "full_catalog_faiss_metrics"
            ],
            "selected_retriever_full_catalog": retrieval_metrics,
            "faiss_candidates_reranked": reranked,
            "existing_baselines_same_logged_candidate_set": {
                name: {
                    "auc": item["auc"],
                    "recall_ndcg": item["recall_ndcg"],
                    "impressions": item["impressions"],
                }
                for name, item in baseline_metrics.items()
            },
            "phase4_two_tower_same_logged_candidate_set": {
                "auc": previous_pair_metrics["auc"],
                "recall_ndcg": previous_pair_metrics["logged_candidate_ranking"]["recall_ndcg"],
                "impressions": previous_pair_metrics["impressions"],
            },
        }

    results = {
        "dataset": "KuaiRand-Pure",
        "model": "shared-representation multi-task ranking network",
        "tasks": {
            "watch_time": (
                "Smooth L1 on log1p(min(play_time_ms / duration_ms, 3.0)); "
                "zero-duration rows masked"
            ),
            "likes": "binary cross entropy with train-derived positive class weight",
            "long_view": (
                "Binary cross entropy with train-derived positive class weight "
                "on label_duration_engaged"
            ),
        },
        "training": {
            "exposure": "normal only",
            "split": (
                "Train only; checkpoint selected by normal validation "
                "logged-candidate long-view NDCG@10"
            ),
            "sample": fit_info["sample"],
            "fit": fit_info,
            "watch_target_mean_ratio": train_watch_mean,
            "seed": seed,
            "batch_size": batch_size,
            "device": str(rank_device),
        },
        "retrieval_tuning": tuning,
        "score_blending": {
            "selected_retrieval_weight": retrieval_weight,
            "selection": "normal validation Recall@10 after reranking",
            "validation_recall_at_10": {str(k): v for k, v in blend_trials.items()},
        },
        "data_split": {
            "timestamp_cutoffs_ms": quality["timestamp_cutoffs_ms"],
            "timestamp_cutoff_utc_dates": quality["timestamp_cutoff_utc_dates"],
            "rows": quality["output_split_rows"],
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "faiss": faiss.__version__,
            "pyspark": pyspark.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "holdouts": holdouts,
        "limitations": [
            (
                "The ranker is evaluated on observed holdout impressions; these "
                "do not form true complete request slates."
            ),
            (
                "Full-catalog target retrieval has one observed positive per "
                "interaction; other candidates have unknown outcomes."
            ),
            (
                "Reranked-positive positions are conditional diagnostics, not "
                "ranking metrics without labels for other candidates."
            ),
            (
                "BCE uses observed non-engagement. Catalog softmax samples items without "
                "verified negative labels."
            ),
            (
                "The watch target caps normalized play time at three durations; "
                "over-duration watch is censored for fitting."
            ),
            (
                "Exposure differences are descriptive, not causal; propensities "
                "and request IDs are unavailable."
            ),
        ],
        "artifacts": {
            "ranker_checkpoint": "ranker.pt",
            "retriever_checkpoint": "retriever.pt",
            "faiss_index": "videos.faiss",
            "retrieval_tuning": "retrieval_tuning.json",
            "evaluation": "evaluation.json",
        },
    }
    (output_dir / "retrieval_tuning.json").write_text(
        json.dumps(tuning, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "evaluation.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return results
