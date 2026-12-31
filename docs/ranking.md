# Multi-task ranking

Run the [data, baseline and retrieval workflows](../README.md) first.

```sh
SPARK_LOCAL_IP=127.0.0.1 python -m honestfeed.ranking --device cpu
```

On a Mac, prefix the command with `OMP_NUM_THREADS=1` if PyTorch and FAISS crash when loaded together. The ignored `artifacts/ranking/` directory holds `ranker.pt` with catalog features, `retriever.pt`, `videos.faiss`, `catalog.json`, `retrieval_tuning.json` and `evaluation.json`. Checkpoints contain learned user embeddings and stay local.

## Selection protocol

All fitting uses normal training interactions. Both model choices use normal validation data. Test reports from earlier phases enter only after selection. The chronological evaluation allows returning users. Each logged impression uses strictly earlier user and video history within its exposure group, including earlier holdout events. No snapshot profile features or monthly statistics enter either model.

The Phase 4 binary classifier distinguishes engaged from non-engaged impressions under the logging policy. Full-catalog search instead competes against 7,583 videos. A uniform top 100 would have expected recall of 100 / 7,583 (1.32%). Exact FAISS inner-product search rules out approximate-index error for the stored vectors.

We compare the saved checkpoint, binary models with four observed negatives per positive, and sampled softmax. Each objective is tried with about 30,000, 90,000 and 220,000 positives. Softmax uses only positives from the latter part of training, with video statistics frozen before the approximate median training timestamp. Each batch draws 512 uniform catalog alternatives and masks matches to each target. Other alternatives may also be relevant. All indexes use normal training history through the training cutoff. Validation Recall@100 selects the retriever with NDCG@100 breaking ties. The training windows differ, so this comparison cannot isolate the effect of the loss.

The ranker trains on all 1,338,902 normal training interactions. It combines 32-dimensional user and video embeddings with prior counts, engagement rates, watch ratios and duration, plus small embeddings for tab, hour and a duration bucket. Tabs are categories, so an embedding fits them better than a single number. A shared 128 to 64 network feeds three heads. AdamW minimizes the watch-time loss, the long-view loss and 0.2 times the like loss.

- Watch time uses smooth L1 on `log1p(min(play_time / duration, 3))`. Predictions convert back to seconds. Errors use uncapped observations.
- Likes use weighted binary cross-entropy on logged likes.
- Long views use weighted binary cross-entropy on watch time reaching the shorter of 18 seconds and the video duration.

Class weights come from the training sample. Zero-duration impressions contribute only to likes. Validation long-view NDCG@10 selects the ranker epoch. The final score reorders the top 100 FAISS candidates using training-only video histories and durations, with mean duration for missing videos. It adds the long-view logit to a weighted retrieval similarity. The weight (4.0, the largest value tried) was chosen by validation Recall@10.

## Evaluation

Logged NDCG uses positive multi-impression buckets by user, source date and tab, matching [the baselines](baselines.md). These buckets can span several requests. Catalog recall tracks one observed positive per query. Other retrieved videos lack judgments. Exposure comparisons are descriptive because eligible inventories, request IDs and propensities are unavailable.

## Results

| Validation Recall@100 | 30,000 positives | 90,000 positives | 220,000 positives |
| --- | ---: | ---: | ---: |
| Binary loss | 1.1% | 2.8% | 1.7% |
| Sampled softmax | 19.5% | 18.9% | 25.1% |

| Test set | Like AUC | Watch-time MAE | MAE from mean watch ratio |
| --- | ---: | ---: | ---: |
| Normal | 0.873 | 21.1 s | 37.9 s |
| Randomized | 0.845 | 18.1 s | 36.1 s |

MAE is mean absolute error. Long-view results with intervals are in [evaluation.md](evaluation.md).

Reranking with the long-view head alone lowered Recall@10, because that head predicts engagement for videos that were already shown and does not say whether a video suits the user. After blending, Recall@10 is 4.4% on normal traffic and 0.3% on randomized traffic. That is level with retrieval on its own, so the ranker does not improve the top 10 by this measure.
