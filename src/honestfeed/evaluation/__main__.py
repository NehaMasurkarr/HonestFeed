"""Compare every saved model on both test sets with 95% bootstrap intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import faiss
import joblib
import numpy as np
import pandas as pd
import torch
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from honestfeed.baselines.models import FEATURE_COLUMNS, TARGET, feature_dict
from honestfeed.evaluation.bootstrap import WeightedAUC, evaluate_models, hit_rate_interval
from honestfeed.ranking.multitask import MultiTaskRanker, class_probability
from honestfeed.ranking.training import RANK_COLUMNS, _predict
from honestfeed.retrieval.__main__ import _dense_features
from honestfeed.retrieval.two_tower import TwoTower

DURATION_EDGES = (0, 18, 60, 120, np.inf)
DURATION_NAMES = ("under 18s", "18-60s", "60-120s", "over 120s")
CATALOG_K = (10, 50, 100)


def load_two_tower(path: Path) -> TwoTower:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = TwoTower(
        saved["user_count"], saved["video_count"], saved["embedding_dim"], saved["hidden_dim"]
    )
    model.load_state_dict(saved["model_state_dict"])
    return model.eval()


def load_ranker(path: Path) -> tuple[MultiTaskRanker, dict[str, Any]]:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = MultiTaskRanker(
        saved["user_count"], saved["video_count"], saved["embedding_dim"], saved["shared_dim"]
    )
    model.load_state_dict(saved["model_state_dict"])
    return model.eval(), saved


@torch.inference_mode()
def two_tower_scores(model: TwoTower, frame: pd.DataFrame, batch_size: int = 8192) -> np.ndarray:
    users = torch.as_tensor(frame["user_id"].to_numpy(np.int64))
    videos = torch.as_tensor(frame["video_id"].to_numpy(np.int64))
    user_features = torch.as_tensor(_dense_features(frame, "user"))
    video_features = torch.as_tensor(_dense_features(frame, "video"))
    parts = [
        model(users[i], videos[i], user_features[i], video_features[i]).numpy()
        for i in torch.arange(len(frame)).split(batch_size)
    ]
    return np.concatenate(parts)


def logistic_scores(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    rows = frame[list(FEATURE_COLUMNS)].astype(object).where(frame[list(FEATURE_COLUMNS)].notna())
    records = rows.where(rows.notna(), None).to_dict("records")
    matrix = bundle["hasher"].transform(feature_dict(row) for row in records)
    return bundle["model"].decision_function(matrix)


@torch.inference_mode()
def catalog_hits(
    model: TwoTower, index: faiss.Index, positives: pd.DataFrame
) -> dict[int, np.ndarray]:
    users = torch.as_tensor(positives["user_id"].to_numpy(np.int64))
    queries = model.encode_users(users, torch.as_tensor(_dense_features(positives, "user")))
    found = index.search(queries.numpy(), max(CATALOG_K))[1]
    match = found == positives["video_id"].to_numpy()[:, None]
    return {k: match[:, :k].any(axis=1).astype(float) for k in CATALOG_K}


def auc_by_duration(frame: pd.DataFrame, scores: dict[str, np.ndarray]) -> dict[str, Any]:
    """AUC inside each duration band, where video length alone cannot help much."""
    bands = pd.cut(frame["duration_seconds"], DURATION_EDGES, labels=DURATION_NAMES, right=False)
    result = {}
    for name in DURATION_NAMES:
        mask = (bands == name).to_numpy()
        labels = frame["label"].to_numpy()[mask]
        result[name] = {
            "impressions": int(mask.sum()),
            "positive_rate": float(labels.mean()),
            "auc": {
                model: WeightedAUC(labels, score[mask])(np.ones(mask.sum()))
                for model, score in scores.items()
            },
        }
    return result


def run(data_dir: Path, artifacts: Path, spark: SparkSession, replicates: int) -> dict[str, Any]:
    popularity = json.loads((artifacts / "baselines/popularity.json").read_text())
    logistic = joblib.load(artifacts / "baselines/logistic_regression.joblib")
    first_tower = load_two_tower(artifacts / "retrieval/two_tower.pt")
    tuned_tower = load_two_tower(artifacts / "ranking/retriever.pt")
    ranker, saved_ranker = load_ranker(artifacts / "ranking/ranker.pt")
    indexes = {
        "two_tower": (first_tower, faiss.read_index(str(artifacts / "retrieval/videos.faiss"))),
        "tuned_two_tower": (
            tuned_tower,
            faiss.read_index(str(artifacts / "ranking/videos.faiss")),
        ),
    }
    interactions = data_dir / "interactions"
    normal_train = spark.read.parquet(str(interactions / "normal")).where("split = 'train'")
    most_engaged = [
        row["video_id"]
        for row in normal_train.where(F.col(TARGET) == 1)
        .groupBy("video_id")
        .count()
        .orderBy(F.desc("count"), "video_id")
        .limit(max(CATALOG_K))
        .collect()
    ]

    report: dict[str, Any] = {
        "interval": "95% percentile bootstrap, resampling users",
        "replicates": replicates,
        "holdouts": {},
    }
    columns = list(dict.fromkeys((*RANK_COLUMNS, *FEATURE_COLUMNS)))
    for exposure in ("normal", "randomized"):
        frame = (
            spark.read.parquet(str(interactions / exposure))
            .where((F.col("split") == "test") & F.col(TARGET).isNotNull())
            .select(*columns)
            .toPandas()
        )
        frame["label"] = frame[TARGET].astype(np.int8)
        scores = {
            "popularity": frame["video_id"]
            .astype(str)
            .map(popularity["video_scores"])
            .fillna(popularity["unknown_video_score"])
            .to_numpy(),
            "logistic_regression": logistic_scores(logistic, frame),
            "two_tower": two_tower_scores(first_tower, frame),
            "multi_task_ranker": _predict(ranker, frame, torch.device("cpu"))["long_view_logit"],
        }
        predicted_rate = class_probability(
            scores["multi_task_ranker"], saved_ranker["positive_weights"]["long_view"]
        ).mean()
        positives = frame[frame["label"] == 1]
        user_ids = positives["user_id"].to_numpy()
        hits = {name: catalog_hits(*pair, positives) for name, pair in indexes.items()}
        hits["most_engaged_videos"] = {
            k: positives["video_id"].isin(most_engaged[:k]).to_numpy(float) for k in CATALOG_K
        }
        report["holdouts"][exposure] = {
            "logged_impressions": evaluate_models(
                frame, scores, reference="logistic_regression", replicates=replicates
            ),
            "ranker_long_view_rate": {
                "predicted": float(predicted_rate),
                "observed": float(frame["label"].mean()),
            },
            "auc_by_video_duration": auc_by_duration(frame, scores),
            "catalog_recall": {
                "queries": len(positives),
                "uniform_guess": {str(k): k / tuned_tower.video_count for k in CATALOG_K},
                **{
                    name: {
                        str(k): hit_rate_interval(user_ids, value, replicates=replicates)
                        for k, value in by_k.items()
                    }
                    for name, by_k in hits.items()
                },
            },
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--master", default="local[2]")
    args = parser.parse_args()
    spark = SparkSession.builder.master(args.master).appName("honestfeed-evaluation").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        report = run(args.data_dir, args.artifacts, spark, args.replicates)
    finally:
        spark.stop()
    output = args.artifacts / "evaluation" / "report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
