# HonestFeed

HonestFeed is a short-video recommender built on [KuaiRand-Pure](https://kuairand.com/), a public dataset of 2.6 million interactions from the Kuaishou app. It finds candidate videos, ranks them, and serves them in a small web feed.

Recommenders are usually tested on data that an earlier recommender produced, which can make a model look better than it is. KuaiRand also logged videos shown at random, so every model here is tested on both kinds of traffic.

![The feed, showing the current video, predictions and the queue](docs/feed.png)

## Results

| Test on held-out days | Normal traffic | Random traffic |
| --- | ---: | ---: |
| Retrieval, correct video in top 100 of 7,583 | 23.3% | 3.3% |
| Most engaged videos, same test | 20.5% | 2.8% |
| Ranker AUC for long views | 0.747 | 0.674 |
| Logistic regression AUC | 0.752 | 0.693 |
| Ranker NDCG@10 | 0.851 | 0.609 |
| Logistic regression NDCG@10 | 0.844 | 0.620 |

- Training on more data, against videos sampled from the whole catalog, raised retrieval Recall@100 on normal traffic from 0.9% to 23.3%.
- The neural ranker orders videos better than logistic regression on normal traffic, but worse on random traffic.
- The ranker predicts a 30% long-view rate on random traffic, where the real rate is 9%. On normal traffic it predicts 31.4% against 31.5%.

[Evaluation](docs/evaluation.md) has the 95% confidence intervals and the limits of these tests.

## How it works

1. **Data:** PySpark cleans the logs, builds user and video history from earlier events only, and splits by time.
2. **Retrieval:** a PyTorch two-tower model and a FAISS index pick 100 candidates.
3. **Ranking:** one network predicts watch time, likes and long views. Watch time is learned relative to video length, so long videos are not favored just for being long.
4. **Feed:** FastAPI serves the recommendations. Each view updates the user's history, and the page refreshes the queue every three videos.

## Setup

You need Python 3.11 or 3.12 and Java 11 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[data,models,api,dev]'
```

Download [KuaiRand-Pure.tar.gz](https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz) (47 MB) and extract it into `data/raw/`.

## Train

Run these in order. Data, models and reports stay local and are not committed.

```sh
export SPARK_LOCAL_IP=127.0.0.1
python -m honestfeed.data
python -m honestfeed.baselines
python -m honestfeed.retrieval
python -m honestfeed.ranking
python -m honestfeed.evaluation
python -m honestfeed.api.export
```

## Run the feed

After training, use either command and open http://localhost:8000.

```sh
uvicorn honestfeed.api.app:app
docker compose up --build
```

| Endpoint | Purpose |
| --- | --- |
| `GET /api/feed/{user_id}` | Ranked videos the user has not seen. New users get popular videos. |
| `POST /api/views` | Record a view and update the user's history |
| `DELETE /api/sessions/{user_id}` | Clear the session |
| `GET /api/users` | Sample user IDs |
| `GET /api/health` | Status |

API documentation is at `/docs`. Sessions are kept in memory and are lost on restart.

## Tests

```sh
python -m pytest -q
ruff check src tests scripts
```

## More detail

[Dataset](docs/dataset.md), [baselines](docs/baselines.md), [retrieval](docs/retrieval.md), [ranking](docs/ranking.md), [evaluation](docs/evaluation.md)

## Citation

Gao et al., "KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos", CIKM 2022. DOI: [10.1145/3511808.3557624](https://doi.org/10.1145/3511808.3557624). See the [dataset notes](docs/dataset.md#licensing-and-attribution) for license terms.
