# HonestFeed

HonestFeed is an interview-scale short-video recommendation system built on KuaiRand-Pure. The project will demonstrate data preparation, candidate retrieval, ranking, exposure-aware evaluation, and feed serving without paid services.

## Project status

**Phase 5 — multi-task ranking.** A PyTorch ranker predicts watch time, likes and long views and reranks FAISS candidates. [Training and evaluation](docs/ranking.md) covers validation selection and separate normal and randomized holdouts. Checkpoints and generated reports stay local.

## Dataset

KuaiRand-Pure is the compact KuaiRand variant: a 47.4 MB archive containing about 194 MB of extracted CSV data. It covers roughly 27K users and 7.6K candidate videos. See [the verified dataset notes](docs/dataset.md) for the official URLs, checksum, CSV headers, license discrepancy, and limitations.

Download the archive from the [official Zenodo record](https://zenodo.org/records/10439422) or its direct file URL:

`https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz`

Do not commit dataset files. Place extracted files under `data/raw/`.

## Local setup

Requires Python 3.11 or 3.12 and Java 11+ for PySpark. Create and activate an isolated environment, then install the project and its development dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[data,models,api,dev]'
```

The install includes CPU-capable PyTorch and FAISS. On macOS, FAISS is CPU-only; this run used PyTorch's MPS backend, with `--device cpu` available as a fallback.

## Data pipeline

With the verified archive extracted under `data/raw/KuaiRand-Pure/`, build the quality report and Parquet feature tables locally:

```sh
SPARK_LOCAL_IP=127.0.0.1 python -m honestfeed.data
python -m pytest -q
ruff check src tests
```

The pipeline uses local Spark, writes outputs under `data/processed/`, keeps standard and randomized exposure separate, and does not train models. Raw and processed data are excluded from Git.

## Baseline models

After building the processed data, train on normal-exposure training rows and evaluate both normal and randomized test holdouts:

```sh
SPARK_LOCAL_IP=127.0.0.1 python -m honestfeed.baselines
python -m pytest -q
ruff check src tests scripts
```

The baselines are a smoothed video-engagement popularity prior and a hashed sparse logistic model trained with SGD log loss. The target is the duration-aware engagement label. AUC is impression-level; Recall@K and NDCG@K rank logged holdout impressions within `(user_id, source date, tab)` buckets, using only buckets with at least two candidates and one positive. These buckets are not original request slates or a full eligible catalog, so top-K metrics are descriptive rather than catalog-retrieval or causal estimates. The evaluation report records metric support and model convergence.

Local models and metrics are written to `artifacts/baselines/` (`logistic_regression.joblib`, `popularity.json`, and `evaluation.json`). They are intentionally not committed or pushed. See [the baseline evaluation notes](docs/baselines.md) for the candidate-set definition, feature policy, actual results, and limitations.

## Two-tower retrieval

After building processed data and baseline results, train the two-tower model on normal-exposure training rows and evaluate both test exposure groups:

```sh
SPARK_LOCAL_IP=127.0.0.1 python -m honestfeed.retrieval
python -m pytest -q
ruff check src tests scripts
```

Training samples observed non-engaged normal impressions as negatives; defaults target 30,000 positives and a 1:4 positive-to-negative ratio. Spark's seeded Bernoulli sampler can return slightly different counts around those targets. The device defaults to MPS/CUDA when available and otherwise CPU; force CPU with `--device cpu`. Outputs are written under ignored `artifacts/retrieval/`: `two_tower.pt`, `videos.faiss`, `catalog.json`, and `evaluation.json`. Logged-bucket ranking metrics use the same candidate grouping as the baselines; separate FAISS full-catalog positive-retrieval metrics rank against all 7,583 videos. Both protocols and their limitations are described in [docs/retrieval.md](docs/retrieval.md).

## Multi-task ranking

After retrieval training, run the [Phase 5 CPU command](docs/ranking.md). The workflow compares retrieval objectives, selects a ranker checkpoint on validation and evaluates both test exposure groups. For tests on macOS, use `OMP_NUM_THREADS=1 python -m pytest -q`.

## Next components

- FastAPI inference service and a lightweight feed UI
- Docker packaging and reproducible local evaluation

## Citation

Gao et al., “KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos,” CIKM 2022. DOI: [10.1145/3511808.3557624](https://doi.org/10.1145/3511808.3557624).
