# Multi-task ranking

Run the [data, baseline and retrieval workflows](../README.md) first. The measured CPU configuration uses one OpenMP thread to avoid a native runtime crash on the development Mac.

```sh
OMP_NUM_THREADS=1 SPARK_LOCAL_IP=127.0.0.1 \
PYSPARK_SUBMIT_ARGS="--driver-memory 512m pyspark-shell" \
python -m honestfeed.ranking --device cpu --master 'local[1]' \
  --retrieval-grid 30000 --ranking-rows 100000 --ranking-epochs 5 \
  --retrieval-epochs 5 --batch-size 512 --seed 42
```

Spark samples approximate row counts. Preserve the input partitions for repeatable seeded sampling. The ignored `artifacts/ranking/` directory holds `ranker.pt` with catalog features, `retriever.pt`, `videos.faiss`, `catalog.json`, `retrieval_tuning.json` and `evaluation.json`. Checkpoints contain learned user embeddings and stay local.

## Selection protocol

All fitting uses normal training interactions. Both model choices use normal validation data. Test reports from earlier phases enter only after selection. The chronological evaluation allows returning users. Each logged impression uses strictly earlier user and video history within its exposure group, including earlier holdout events. No snapshot profile features or monthly statistics enter either model.

The Phase 4 binary classifier distinguishes engaged from non-engaged impressions under the logging policy. Full-catalog search instead competes against 7,583 videos. A uniform top 100 would have expected recall of 100 / 7,583 (1.32%). Exact FAISS inner-product search rules out approximate-index error for the stored vectors.

We compare the saved checkpoint, a fresh binary model with four observed negatives per positive as the sampling target, and sampled softmax. Softmax uses only positives from the latter part of training, with video statistics frozen before the approximate median training timestamp. Each batch draws 512 uniform catalog alternatives and masks matches to each target. Other alternatives may also be relevant. All indexes use normal training history through the training cutoff. Validation Recall@100 selects the retriever with NDCG@100 breaking ties. The training windows differ, so this comparison cannot isolate the effect of the loss.

The ranker combines 32-dimensional user and video embeddings with prior counts, engagement rates, watch ratios, duration, tab and hour. A shared 128 → 64 MLP feeds three heads. AdamW minimizes the sum of their losses.

- Watch time uses smooth L1 on `log1p(min(play_time / duration, 3))`. Predictions convert back to seconds. Errors use uncapped observations.
- Likes use weighted binary cross-entropy on logged likes.
- Long views use weighted binary cross-entropy on watch time reaching the shorter of 18 seconds and the video duration.

Class weights come from the training sample. Zero-duration impressions contribute only to likes. Validation long-view NDCG@10 selects the ranker epoch. The long-view head reorders the top 100 FAISS candidates using training-only video histories and durations, with mean duration for missing videos.

## Evaluation

Logged NDCG uses positive multi-impression buckets by user, source date and tab, matching [the baselines](baselines.md). These buckets can span several requests. Catalog recall tracks one observed positive per query. Other retrieved videos lack judgments. Exposure comparisons are descriptive because eligible inventories, request IDs and propensities are unavailable.
