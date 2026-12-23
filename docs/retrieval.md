# Two-tower retrieval

The reproducible entry point is `SPARK_LOCAL_IP=127.0.0.1 python -m honestfeed.retrieval`. It reads the Phase 2 Parquet and Phase 3 baseline evaluation, trains locally, writes artifacts to ignored `artifacts/retrieval/`, and evaluates the normal and randomized test splits independently. Defaults use 5 epochs, 32-dimensional embeddings, seed 42, and a 30,000-positive sampling target with a 1:4 positive-to-negative ratio. Spark uses seeded Bernoulli sampling, so the realized class counts may vary slightly around those targets. `--device auto` prefers CUDA, then Apple MPS, then CPU; `--device cpu` forces CPU execution.

## Model and training data

The user tower embeds `user_id` and transforms three pre-event features: log prior event count, prior engagement rate, and clipped prior watch ratio. The video tower embeds `video_id` and uses the analogous video history features. Both towers produce normalized 32-dimensional vectors; their scaled dot product is trained with binary cross entropy. No current-interaction labels, current watch times, monthly aggregates, or undated profile snapshots enter either tower.

Training uses only the normal exposure **train** split and target `label_duration_engaged`. Negatives are sampled from observed normal training impressions whose label is zero (up to four per sampled positive); they are not synthetic random-catalog items or verified dislikes. The seed is applied to Spark sampling, NumPy shuffling, and PyTorch initialization. On the recorded run, 30,024 positive and 120,122 negative rows were sampled from 445,792 available positives and 865,365 available negatives. Mean BCE loss by epoch was 0.462, 0.414, 0.368, 0.327, and 0.297. The run used Apple MPS; set `--device cpu` for the CPU fallback. MPS operations may not be bit-for-bit deterministic across hardware or library versions.

For the offline FAISS item index, video-history count, engagement rate, and watch ratio are aggregated from the normal training split only and frozen at the training cutoff. All 7,583 candidate-pool videos are indexed; unseen-in-training items receive zero history features and retain their learned video-ID embedding. The index is `IndexFlatIP` over L2-normalized vectors, i.e. exact cosine-score search rather than an approximate ANN structure. The small catalog makes exact indexing practical here.

## Evaluation

Two evaluation views are reported separately:

1. **Logged candidate buckets** use the same observed test-impression groups as Phase 3: `(user_id, source date, tab)`, with one logged impression per candidate and repeated video impressions retained. A two-tower score is computed for each logged row using its point-in-time user and video histories, then Recall@5/10 and NDCG@5/10 are macro-averaged over groups with at least two candidates and one positive. This is directly comparable to the popularity/logistic baselines, but it is not FAISS retrieval over the whole catalog.
2. **FAISS full-catalog positive retrieval** uses every valid-duration positive test interaction as a query, its pre-event user history to form the query vector, and all 7,583 indexed videos as candidates. Each query has its observed positive video as its single relevant target. Recall@K is the fraction of these positive queries whose target appears in the top K; NDCG uses the reciprocal logarithmic rank of that single target. This evaluates retrieval against the released item pool, not a complete request-level slate or all legally/operationally eligible inventory.

The full-catalog test targets are positives only. They provide a target-hit rate and are not a per-request precision/recall evaluation over known negatives. Logged-bucket metrics are the fairer comparison to Phase 3 baselines. Neither protocol supports causal conclusions: exposure groups differ in policy, volumes, and engagement base rates, and the dataset logs do not provide propensity values or exact request slate IDs. No inverse-propensity or policy-value metric is claimed.

## Actual measured results

Results were generated on 2026-12-23 using PyTorch 2.16.0, FAISS 1.16.1, PySpark 3.5.10, Python 3.12.7, seed 42, and the defaults above. Logged-bucket metrics use the same test rows and candidate groups as the Phase 3 models.

### Same logged candidate buckets

| Exposure | Model | Impressions | Positive rate | AUC | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | Popularity | 38,392 | 31.50% | 0.6774 | 0.9815 | 0.8355 | 0.9987 | 0.8425 |
| Normal | Logistic regression | 38,392 | 31.50% | 0.7521 | 0.9820 | 0.8374 | 0.9984 | 0.8443 |
| Normal | Two-tower pair score | 38,392 | 31.50% | 0.6571 | 0.9813 | 0.8305 | 0.9984 | 0.8378 |
| Randomized | Popularity | 285,320 | 8.89% | 0.5643 | 0.7152 | 0.5373 | 0.8831 | 0.6010 |
| Randomized | Logistic regression | 285,320 | 8.89% | 0.6926 | 0.7363 | 0.5583 | 0.8996 | 0.6206 |
| Randomized | Two-tower pair score | 285,320 | 8.89% | 0.6191 | 0.7206 | 0.5475 | 0.8879 | 0.6112 |

Normal ranking metrics have 4,217 positive multi-candidate groups; randomized metrics have 13,756. The group sizes and support are unequal, particularly on normal exposure, where mean logged group size is 1.57 versus 5.82 for randomized.

### FAISS, full-catalog target retrieval

| Test exposure | Positive interaction queries | Candidate videos | Recall@10 | NDCG@10 | Recall@50 | NDCG@50 | Recall@100 | NDCG@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 12,093 | 7,583 | 0.00025 | 0.00008 | 0.00364 | 0.00079 | 0.00910 | 0.00167 |
| Randomized | 25,363 | 7,583 | 0.00059 | 0.00021 | 0.00576 | 0.00127 | 0.01187 | 0.00226 |

The full-catalog retrieval hit rates are low: the learned item/user representations did not retrieve many held-out positive targets into the top 100. This is an observed limitation, not hidden by the more favorable, much smaller logged buckets. Possible next investigations include validation-only objective/negative-sampling tuning, stronger content features with verified as-of availability, and more training examples; do not tune on the reported test outcomes.

## Local artifacts and reproducibility

The successful run writes:

- `artifacts/retrieval/two_tower.pt` — model weights and architecture metadata.
- `artifacts/retrieval/videos.faiss` — exact FAISS inner-product index.
- `artifacts/retrieval/catalog.json` — vector-to-video ID mapping and index semantics.
- `artifacts/retrieval/evaluation.json` — split cutoffs, sampled row counts, loss by epoch, versions, comparison metrics, and limitations.

These files remain local and are ignored by Git. In particular, the checkpoint contains learned user-ID embeddings, so keeping generated model artifacts out of the public repository avoids publishing data-derived user representations. The source, script, and measured results are committed in this phase; rerun the data and baseline pipelines before retrieval training if their local outputs are missing.
