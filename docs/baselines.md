# Baseline recommendation models

Baseline training was run locally on the verified KuaiRand-Pure Parquet outputs on 2026-12-23. The reproducible entry point is `python -m honestfeed.baselines`; `scripts/train_baselines.py` is a thin CLI wrapper. Inputs are `data/processed/interactions/{normal,randomized}`. The run trains only on the **normal** train split and evaluates the **test** split independently for each exposure group. Validation is not used for fitting or model selection.

## Models and feature controls

- **Popularity:** per-video duration-engagement rate with 20-impression Bayesian smoothing toward the normal-training global rate. Unseen videos receive the global training prior.
- **Logistic regression:** sparse hashed categorical/numeric features trained with `SGDClassifier(loss="log_loss", average=True)`, L2 regularization (`alpha=1e-5`), seed 42, and a 262,144-dimensional `FeatureHasher`. The optimizer converged in 20 epochs on this run. It uses user ID, video ID, tab, hour, duration, and strictly prior user/video history counts and engagement/watch ratios.
- The target is `label_duration_engaged`, the duration-aware long-view rule. Rows with zero/undefined duration labels are excluded from both fit and evaluation.
- Same-interaction labels, play time, and watch-ratio outcomes are never model inputs. Monthly video statistics and undated user/video snapshots are excluded. The source date is used only to form evaluation buckets, not as a model input.

## Evaluation protocol

**AUC** is impression-level ROC AUC over all valid-duration holdout impressions. **Recall@K** and **NDCG@K** use binary duration-engaged relevance. Candidate groups are all valid-duration *observed logged impressions* with the same `(user_id, source date, tab)`. Each impression is one candidate; repeated video impressions remain separate. To avoid trivial singleton scores, ranking metrics are macro-averaged only over groups with at least two candidates and at least one positive. Zero-positive and singleton groups do not contribute to Recall/NDCG; all eligible labeled rows still contribute to AUC.

These groupings are proxies, not real request/slate IDs: the released logs do not identify a complete recommendation slate or all eligible/unexposed videos. Therefore, Recall/NDCG are descriptive within logged exposure buckets, not full-catalog retrieval metrics. Cross-exposure differences are not causal estimates. The randomized and normal logs differ in policy, class balance, and volume; no propensity scores are supplied for inverse-propensity or policy-value estimation.

## Actual test results

Metrics below use only positive-duration test impressions. AUC covers every listed impression. Ranking denominators are the positive multi-candidate groups shown below.

| Exposure | Model | Impressions | Positive rate | AUC | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | Popularity | 38,392 | 31.50% | 0.6774 | 0.9815 | 0.8355 | 0.9987 | 0.8425 |
| Normal | Logistic regression | 38,392 | 31.50% | 0.7521 | 0.9820 | 0.8374 | 0.9984 | 0.8443 |
| Randomized | Popularity | 285,320 | 8.89% | 0.5643 | 0.7152 | 0.5373 | 0.8831 | 0.6010 |
| Randomized | Logistic regression | 285,320 | 8.89% | 0.6926 | 0.7363 | 0.5583 | 0.8996 | 0.6206 |

Normal test had 24,520 `(user_id, date, tab)` groups, of which 7,567 had at least two candidates and 4,217 had both at least two candidates and a positive. Randomized test had 49,066 groups, 36,796 multi-candidate groups, and 13,756 positive multi-candidate groups. Mean bucket sizes across all groups were 1.57 and 5.82 impressions respectively. The normal ranking metrics are consequently supported by fewer, smaller candidate buckets and should be read with that limitation in mind.

Both baselines have higher AUC and top-K ranking metrics on the normal holdout than the randomized holdout in this run. This is a descriptive difference across different exposure distributions and positive rates, not evidence that a model causes better outcomes or that the randomized split is an unbiased offline policy-value estimate. The logistic model improves the reported AUC and NDCG over popularity for each exposure; the ranking changes are modest on the normal holdout and larger on randomized.

## Reproduction and local artifacts

Run `SPARK_LOCAL_IP=127.0.0.1 python -m honestfeed.baselines` after the data pipeline. The command writes `artifacts/baselines/logistic_regression.joblib`, `artifacts/baselines/popularity.json`, and `artifacts/baselines/evaluation.json`. These generated files are intentionally ignored by Git; exact metrics and estimator metadata are also summarized above. The evaluation JSON records split, support, target, candidate grouping, solver, convergence, and limitations.
