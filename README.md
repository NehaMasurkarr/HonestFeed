# HonestFeed

HonestFeed is an interview-scale short-video recommendation system built on KuaiRand-Pure. The project will demonstrate data preparation, candidate retrieval, ranking, exposure-aware evaluation, and feed serving without paid services.

## Project status

**Phase 2 — data engineering and feature engineering.** The official KuaiRand-Pure archive is checksum-verified; the reproducible Spark pipeline and leakage-aware Parquet splits are implemented. No recommendation models have been trained and no model results have been produced.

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

The install includes CPU-capable PyTorch and FAISS. On macOS, FAISS is CPU-only; PyTorch's Apple Silicon acceleration is optional and has not been benchmarked for this project.

## Data pipeline

With the verified archive extracted under `data/raw/KuaiRand-Pure/`, build the quality report and Parquet feature tables locally:

```sh
SPARK_LOCAL_IP=127.0.0.1 python -m honestfeed.data
python -m pytest -q
ruff check src tests
```

The pipeline uses local Spark, writes outputs under `data/processed/`, keeps standard and randomized exposure separate, and does not train models. Raw and processed data are excluded from Git.

## Planned components

- PySpark data preparation and quality checks
- Popularity and logistic-regression baselines
- PyTorch two-tower candidate retrieval with FAISS
- Multi-task ranking and duration-aware watch-time prediction
- Separate analysis of normal and randomized exposure
- FastAPI inference service and a lightweight feed UI
- Docker packaging and reproducible local evaluation

Results will be added only after running and validating the corresponding experiments.

## Citation

Gao et al., “KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos,” CIKM 2022. DOI: [10.1145/3511808.3557624](https://doi.org/10.1145/3511808.3557624).
