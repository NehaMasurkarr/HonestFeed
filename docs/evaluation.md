# Evaluation

`python -m honestfeed.evaluation` scores every saved model on both test sets and writes `artifacts/evaluation/report.json`.

## Intervals

All ranges are 95% percentile bootstrap intervals from 1,000 replicates. Users are resampled rather than rows, because one user's impressions are correlated. Differences between models use the same resampled users. The intervals cover sampling of test users only, not retraining with other seeds.

## Logged impressions

The target is a long view: watching at least 18 seconds, or the whole video if it is shorter. Ranking metrics use the logged buckets described in [baselines.md](baselines.md).

### Normal exposure (38,392 impressions, 14,626 users)

| Model | AUC | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
| --- | --- | --- | --- | --- | --- |
| Popularity | 0.677 (0.671 to 0.683) | 0.982 (0.978 to 0.985) | 0.835 (0.828 to 0.842) | 0.999 (0.998 to 0.999) | 0.843 (0.836 to 0.849) |
| Logistic regression | 0.752 (0.746 to 0.758) | 0.982 (0.979 to 0.985) | 0.837 (0.830 to 0.843) | 0.998 (0.998 to 0.999) | 0.844 (0.837 to 0.850) |
| First two-tower | 0.657 (0.651 to 0.664) | 0.981 (0.978 to 0.985) | 0.830 (0.824 to 0.836) | 0.998 (0.997 to 0.999) | 0.838 (0.831 to 0.843) |
| Multi-task ranker | 0.747 (0.741 to 0.753) | 0.982 (0.979 to 0.986) | 0.844 (0.837 to 0.851) | 0.998 (0.997 to 0.999) | 0.851 (0.845 to 0.857) |

Ranker minus logistic regression: AUC -0.005 (-0.007 to -0.003), NDCG@10 0.007 (0.003 to 0.011).

### Randomized exposure (285,320 impressions, 22,712 users)

| Model | AUC | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
| --- | --- | --- | --- | --- | --- |
| Popularity | 0.564 (0.560 to 0.568) | 0.715 (0.708 to 0.723) | 0.537 (0.531 to 0.544) | 0.883 (0.878 to 0.888) | 0.601 (0.595 to 0.606) |
| Logistic regression | 0.693 (0.688 to 0.697) | 0.736 (0.729 to 0.743) | 0.558 (0.552 to 0.564) | 0.899 (0.894 to 0.904) | 0.620 (0.615 to 0.625) |
| First two-tower | 0.619 (0.614 to 0.624) | 0.721 (0.713 to 0.728) | 0.548 (0.541 to 0.554) | 0.888 (0.883 to 0.893) | 0.611 (0.606 to 0.616) |
| Multi-task ranker | 0.674 (0.669 to 0.679) | 0.728 (0.721 to 0.736) | 0.545 (0.539 to 0.552) | 0.894 (0.889 to 0.899) | 0.609 (0.604 to 0.614) |

Ranker minus logistic regression: AUC -0.018 (-0.022 to -0.015), NDCG@10 -0.011 (-0.014 to -0.007).

On normal traffic the ranker orders each bucket better than logistic regression, with slightly lower AUC. On randomized traffic it is worse on both. One likely reason is that a larger model picks up more of the habits of the recommender that produced the training data, but this test does not prove it.

## Exposure bias

| Test set | Predicted long-view rate | Observed long-view rate |
| --- | ---: | ---: |
| Normal | 31.4% | 31.5% |
| Randomized | 29.9% | 8.9% |

The ranker is well calibrated on normal traffic and predicts more than three times the observed rate on randomized traffic. Its probabilities should not be read as engagement rates for videos the feed would not normally show. The two logs also differ in other ways, so this gap is descriptive and not a causal estimate.

## Finding the video in the full catalog

Each long view in the test set is a query, and the model must find that video among all 7,583.

| Method | Normal Recall@10 | Normal Recall@100 | Randomized Recall@10 | Randomized Recall@100 |
| --- | --- | --- | --- | --- |
| Random guess | 0.1% | 1.3% | 0.1% | 1.3% |
| Most engaged videos | 4.2% (3.8% to 4.5%) | 20.5% (19.8% to 21.2%) | 0.4% (0.3% to 0.4%) | 2.8% (2.6% to 3.0%) |
| First two-tower | 0.0% (0.0% to 0.1%) | 0.9% (0.7% to 1.1%) | 0.1% (0.0% to 0.1%) | 1.2% (1.1% to 1.3%) |
| Tuned two-tower | 4.4% (4.1% to 4.9%) | 23.3% (22.5% to 24.1%) | 0.3% (0.2% to 0.4%) | 3.3% (3.1% to 3.5%) |

The tuned retriever beats a list of the most engaged videos at 100 candidates on both test sets. At 10 candidates the intervals overlap.

## Video duration

AUC within duration bands, where video length alone gives little help.

| Test set | Duration | Impressions | Logistic regression | Multi-task ranker |
| --- | --- | ---: | ---: | ---: |
| Normal | under 18s | 6,153 | 0.778 | 0.770 |
| Normal | 18-60s | 10,754 | 0.754 | 0.752 |
| Normal | 60-120s | 8,355 | 0.752 | 0.747 |
| Normal | over 120s | 13,130 | 0.730 | 0.723 |
| Randomized | under 18s | 40,262 | 0.707 | 0.698 |
| Randomized | 18-60s | 70,207 | 0.699 | 0.688 |
| Randomized | 60-120s | 82,249 | 0.691 | 0.671 |
| Randomized | over 120s | 92,602 | 0.689 | 0.664 |

The ranker still separates long views from short ones inside every band, so it is not only using video length. It is weakest on videos over two minutes.
