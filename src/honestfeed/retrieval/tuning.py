"""Validation-only search for a better two-tower candidate retriever."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
import torch
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from honestfeed.retrieval.__main__ import (
    _catalog_vectors,
    _dense_features,
    _full_catalog_positive_recall,
    _item_features_as_of_train,
    sample_training_rows,
)
from honestfeed.retrieval.two_tower import TwoTower, resolve_device


def _fit_trial(
    sampled: pd.DataFrame,
    user_count: int,
    video_count: int,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    catalog: np.ndarray | None = None,
) -> tuple[TwoTower, list[float]]:
    if catalog is not None:
        sampled = sampled[sampled["label_duration_engaged"] == 1]
        features = torch.as_tensor(catalog, device=device)
    user_ids = sampled["user_id"].to_numpy(dtype=np.int64)
    video_ids = sampled["video_id"].to_numpy(dtype=np.int64)
    labels = sampled["label_duration_engaged"].to_numpy(dtype=np.float32)
    user_features = _dense_features(sampled, "user")
    video_features = _dense_features(sampled, "video")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TwoTower(user_count, video_count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    epoch_losses = []
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(sampled))
        total_loss = 0.0
        seen = 0
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            users = torch.as_tensor(user_ids[rows], dtype=torch.long, device=device)
            videos = torch.as_tensor(video_ids[rows], dtype=torch.long, device=device)
            user_dense = torch.as_tensor(user_features[rows], device=device)
            video_dense = torch.as_tensor(video_features[rows], device=device)
            targets = torch.as_tensor(labels[rows], device=device)
            optimizer.zero_grad(set_to_none=True)
            if catalog is None:
                logits = model(users, videos, user_dense, video_dense)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
            else:
                candidates = torch.randperm(video_count, device=device)[:512]
                queries = model.encode_users(users, user_dense)
                positives = model.encode_videos(videos, features[videos])
                negatives = model.encode_videos(candidates, features[candidates])
                hits = (queries * positives).sum(dim=1, keepdim=True)
                scores = (queries @ negatives.T).masked_fill(
                    videos[:, None] == candidates, -torch.inf
                )
                logits = torch.cat([hits, scores], dim=1) * 10
                loss = torch.nn.functional.cross_entropy(logits, torch.zeros_like(videos))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(rows)
            seen += len(rows)
        epoch_losses.append(total_loss / seen)
    return model, epoch_losses


def tune_retriever(
    train: DataFrame,
    validation: DataFrame,
    user_count: int,
    video_count: int,
    *,
    checkpoint_path: Path,
    index_path: Path,
    device_name: str = "auto",
    positive_targets: tuple[int, ...] = (30_000, 90_000, 220_000),
    negative_ratio: int = 4,
    epochs: int = 5,
    batch_size: int = 1024,
    seed: int = 42,
) -> tuple[TwoTower, faiss.Index, np.ndarray, dict[str, Any]]:
    """Select a retriever using normal-exposure validation positives only."""
    device = resolve_device(device_name)
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    old = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    old_model = TwoTower(
        old["user_count"], old["video_count"], old["embedding_dim"], old["hidden_dim"]
    ).to(device)
    old_model.load_state_dict(old["model_state_dict"])
    old_model.eval()
    old_index = faiss.read_index(str(index_path))
    evaluations = [
        {
            "trial": "phase4_checkpoint",
            "validation_full_catalog": _full_catalog_positive_recall(
                old_model, old_index, validation, device
            ),
        }
    ]
    best_recall, best_ndcg = _selection_values(evaluations[0]["validation_full_catalog"])
    selected_model, selected_index = old_model, old_index
    selected_features = _item_features_as_of_train(train, video_count)
    selected_trial = "phase4_checkpoint"

    trials = [("bce", n) for n in positive_targets]
    trials += [("catalog_softmax", n) for n in positive_targets]
    for objective, max_positive in trials:
        snapshot = None
        trial_train = train
        if objective == "catalog_softmax":
            cutoff = int(train.approxQuantile("time_ms", [0.5], 0.001)[0])
            snapshot = _item_features_as_of_train(
                train.where(F.col("time_ms") < cutoff), video_count
            )
            trial_train = train.where(F.col("time_ms") >= cutoff)
        sampled, sampling = sample_training_rows(
            trial_train,
            max_positive=max_positive,
            negative_ratio=negative_ratio,
            seed=seed,
        )
        if snapshot is not None:
            sampling["history_before_ms"] = cutoff
            sampling["uniform_candidates_per_batch"] = min(512, video_count)
            sampling["logged_negatives_used"] = 0
        trial_model, losses = _fit_trial(
            sampled,
            user_count,
            video_count,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            catalog=snapshot,
        )

        vectors = _catalog_vectors(trial_model, selected_features, device)
        trial_index = faiss.IndexFlatIP(trial_model.embedding_dim)
        trial_index.add(vectors)
        metric = _full_catalog_positive_recall(trial_model, trial_index, validation, device)
        evaluation = {
            "trial": f"{objective}_positive_target_{max_positive}",
            "sampling": sampling,
            "epoch_mean_loss": losses,
            "validation_full_catalog": metric,
        }
        print(
            f"{objective} ({max_positive}): val R@100 {_selection_values(metric)[0]:.6f}",
            flush=True,
        )
        evaluations.append(evaluation)
        recall, ndcg = _selection_values(metric)
        if (recall, ndcg) > (best_recall, best_ndcg):
            best_recall, best_ndcg = recall, ndcg
            selected_model, selected_index = trial_model, trial_index
            selected_trial = evaluation["trial"]

    return (
        selected_model,
        selected_index,
        selected_features,
        {
            "selection_split": "normal validation only",
            "selection_metric": "full-catalog positive Recall@100; NDCG@100 tie-breaker",
            "selected_trial": selected_trial,
            "trials": evaluations,
            "seed": seed,
            "device": str(device),
        },
    )


def _selection_values(metrics: dict[str, Any]) -> tuple[float, float]:
    values = metrics.get("recall_ndcg", {}).get("100", {})
    return float(values.get("recall") or 0.0), float(values.get("ndcg") or 0.0)


def save_selected_retriever(
    model: TwoTower,
    index: faiss.Index,
    catalog_features: np.ndarray,
    output_dir: Path,
    tuning_report: dict[str, Any],
    *,
    seed: int,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
            "user_count": model.user_count,
            "video_count": model.video_count,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": model.hidden_dim,
            "seed": seed,
            "target": "label_duration_engaged",
            "features_as_of": "normal train interactions; user queries use point-in-time history",
            "tuning_report": tuning_report,
        },
        output_dir / "retriever.pt",
    )
    faiss.write_index(index, str(output_dir / "videos.faiss"))
    catalog = {
        "index_type": "IndexFlatIP",
        "similarity": "cosine similarity over normalized two-tower vectors",
        "video_ids": list(range(model.video_count)),
        "catalog_vectors": int(index.ntotal),
        "dimension": int(index.d),
        "video_history_features": "normal-exposure training rows only",
        "feature_rows": int(catalog_features.shape[0]),
    }
    (output_dir / "catalog.json").write_text(
        json.dumps(catalog, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"checkpoint": "retriever.pt", "faiss_index": "videos.faiss", "catalog": "catalog.json"}
