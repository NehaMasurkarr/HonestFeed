# KuaiRand-Pure: verification and data notes

Verified against the authors' [KuaiRand site](https://kuairand.com/), [source repository](https://github.com/chongminggao/KuaiRand), and [Zenodo record 10439422](https://zenodo.org/records/10439422) on 2026-12-23. The Zenodo HTML page was bot-protected in this check; its public API record and direct archive endpoint were accessible. The official archive was downloaded, its MD5 verified, and its actual CSV headers checked against the published schemas.

## Identity, download, and integrity

- Official dataset: *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos*, Gao et al., CIKM 2022, DOI [10.1145/3511808.3557624](https://doi.org/10.1145/3511808.3557624).
- Official Pure archive: [KuaiRand-Pure.tar.gz](https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz).
- Zenodo record: published, open access; API listed the file transfer as completed. A direct HTTP HEAD request returned `200 OK`, `application/octet-stream`, `47,432,272` bytes, and MD5 `0820331067a3784d9691136f772b35a7`. The local downloaded archive matched this MD5.
- The authors describe KuaiRand-Pure as about 194 MB extracted (184 MB logs plus about 10 MB features). It is the compact candidate-pool version, not the full sequential log release.
- The authors also list larger alternatives: KuaiRand-1K (about 4.3 GB extracted) and KuaiRand-27K (about 46 GB extracted). The Pure version is the sensible interview deadline choice.

The direct download is free. The verified archive is extracted under `data/raw/`; original filenames are retained. The archive and extracted data are excluded from Git.

## Licensing and attribution

**There is a licensing discrepancy:** the Zenodo API record metadata declares **CC BY 4.0**, while the downloaded official archive includes a `LICENSE` file identifying **CC BY-SA 4.0**, which also matches the authors' GitHub documentation repository. Do not assume the record metadata supersedes the license included with the files. Until the authors clarify, retain the archive notice, attribute and cite the source, and use CC BY-SA-compatible terms for any redistribution of covered dataset material. Do not treat a public download as a license for Kuaishou's video media or assume the CSVs contain video assets. This project uses the metadata/log release only. This is a conservative project note, not legal advice.

## KuaiRand-Pure files

The authors document these six files inside the archive:

| File | Approx. size | Contents |
| --- | ---: | --- |
| `log_random_4_22_to_5_08_pure.csv` | 83 MB | Random-intervention interactions |
| `log_standard_4_08_to_4_21_pure.csv` | 80 MB | Standard-feed interactions from the preceding two weeks |
| `log_standard_4_22_to_5_08_pure.csv` | 21 MB | Standard-feed interactions for the later period |
| `user_features_pure.csv` | 3.4 MB | User profile and encoded features |
| `video_features_basic_pure.csv` | 612 KB | Basic video/author metadata |
| `video_features_statistic_pure.csv` | 6.3 MB | Aggregated video statistics |

The authors report 27,285 users and 7,583 candidate-pool videos for Pure. Their overview reports 1,436,609 standard-policy interactions and 1,186,059 random-policy interactions; these are dataset overview counts, not results from HonestFeed. The author site says approximately 0.37% of interactions in the standard feed were replaced by random videos. The separate random-intervention log and the `is_rand` field should not be collapsed into one exposure definition without checking each file's semantics.

## Documented CSV schemas

These are the columns described by the authors for the corresponding CSV families. The downloaded archive's actual headers were parsed with Python's CSV reader and matched these schemas: 19 columns in each log, 31 user features, 12 basic video features, and 52 video-statistic features. No rows or labels were changed during this header check.

### Interaction logs (`log_*.csv`) — 19 columns

`user_id`, `video_id`, `date`, `hourmin`, `time_ms`, `is_click`, `is_like`, `is_follow`, `is_comment`, `is_forward`, `is_hate`, `long_view`, `play_time_ms`, `duration_ms`, `profile_stay_time`, `comment_stay_time`, `is_profile_enter`, `is_rand`, `tab`.

`is_click` is not an identical concept in both app UIs: the authors document it as a click in the two-column UI and a valid-play signal in the single-column UI. `play_time_ms` and `duration_ms` are milliseconds. `is_rand` indicates a randomly intervened video. `tab` indicates scenario and is documented in the range 0–14. Do not interpret these fields as generic labels without preserving the documented semantics.

### User features (`user_features_pure.csv`) — 31 columns

`user_id`, `user_active_degree`, `is_lowactive_period`, `is_live_streamer`, `is_video_author`, `follow_user_num`, `follow_user_num_range`, `fans_user_num`, `fans_user_num_range`, `friend_user_num`, `friend_user_num_range`, `register_days`, `register_days_range`, then `onehot_feat0` through `onehot_feat17` inclusive. The `onehot_feat*` values are encoded categorical features; the authors do not disclose their semantic meanings.

### Basic video features (`video_features_basic_pure.csv`) — 12 columns

`video_id`, `author_id`, `video_type`, `upload_dt`, `upload_type`, `visible_status`, `video_duration`, `server_width`, `server_height`, `music_id`, `music_type`, `tag`.

### Video statistics (`video_features_statistic_pure.csv`) — 52 columns

`video_id`, `counts`, `show_cnt`, `show_user_num`, `play_cnt`, `play_user_num`, `play_duration`, `complete_play_cnt`, `complete_play_user_num`, `valid_play_cnt`, `valid_play_user_num`, `long_time_play_cnt`, `long_time_play_user_num`, `short_time_play_cnt`, `short_time_play_user_num`, `play_progress`, `comment_stay_duration`, `like_cnt`, `like_user_num`, `click_like_cnt`, `double_click_cnt`, `cancel_like_cnt`, `cancel_like_user_num`, `comment_cnt`, `comment_user_num`, `direct_comment_cnt`, `reply_comment_cnt`, `delete_comment_cnt`, `delete_comment_user_num`, `comment_like_cnt`, `comment_like_user_num`, `follow_cnt`, `follow_user_num`, `cancel_follow_cnt`, `cancel_follow_user_num`, `share_cnt`, `share_user_num`, `download_cnt`, `download_user_num`, `report_cnt`, `report_user_num`, `reduce_similar_cnt`, `reduce_similar_user_num`, `collect_cnt`, `collect_user_num`, `cancel_collect_cnt`, `cancel_collect_user_num`, `direct_comment_user_num`, `reply_comment_user_num`, `share_all_cnt`, `share_all_user_num`, `outsite_share_all_cnt`.

The authors describe these as aggregated daily/scenario statistics over about a month. These are historical item aggregates, not contemporaneous interaction features; using them for a future-time prediction can leak future information. Exclude them from a baseline unless their cutoff relative to the target interaction is justified.

## Measured data quality and distributions

The following values were computed from the downloaded CSVs with the local Spark pipeline. Input counts and signal rates below are before exact-row deduplication; output split counts are after it. Quantiles use Spark `percentile_approx` with 10,000 accuracy.

| Input log | Rows | Exact duplicate rows removed | Additional rows sharing `(user_id, video_id, time_ms, tab)` | Users | Videos | Source `date` range |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Standard, 2022-04-08 to 2022-04-21 | 1,141,112 | 15,609 | 16,580 | 26,210 | 7,538 | 20220409–20220421 |
| Standard, 2022-04-22 to 2022-05-08 | 295,497 | 6,378 | 6,893 | 25,877 | 6,618 | 20220422–20220508 |
| Randomized, 2022-04-22 to 2022-05-08 | 1,186,059 | 10 | 10 | 27,285 | 7,583 | 20220422–20220508 |

Only exact duplicate rows are removed. Rows that share the event key but differ in other fields are retained; these may represent repeated or conflicting events and should not be silently collapsed. The event-key figure counts rows beyond one distinct key row, not the number of duplicate-key groups. Interaction logs had no missing values across the documented columns. All three dimension tables had unique keys: 27,285 users and 7,583 rows in each video table.

| Feature table | Missing values observed |
| --- | --- |
| User snapshot | `onehot_feat4`: 874; each of `onehot_feat12`–`onehot_feat17`: 714 |
| Basic video metadata | `video_duration`: 239; `music_type`: 203; `tag`: 96 |
| Monthly video statistics | None |

Missing side-table values are preserved, with per-field missing indicators added to user features. No fill values are treated as observed values.

### Feedback rates in the raw logs

Rates are percentages of rows and are reported separately by source. In particular, `is_click` is not directly comparable across all UI scenarios, per the authors' definition.

| Signal | Standard early | Standard late | Randomized |
| --- | ---: | ---: | ---: |
| `is_click` | 46.345% | 44.500% | 17.616% |
| `long_view` | 33.662% | 31.338% | 8.496% |
| `is_like` | 1.868% | 1.771% | 0.480% |
| `is_follow` | 0.101% | 0.133% | 0.026% |
| `is_comment` | 0.257% | 0.246% | 0.035% |
| `is_forward` | 0.100% | 0.083% | 0.034% |
| `is_hate` | 0.042% | 0.078% | 0.114% |
| `is_profile_enter` | 2.539% | 1.869% | 0.556% |

The source logs contain 24,076 / 4,798 / 36,920 zero-duration rows (early standard / late standard / randomized). Positive-duration rows whose `long_view` differs from the authors' published duration rule number 2,688 / 732 / 1,208. These observations are preserved: the pipeline emits the original flag and a separate rule-derived label rather than silently replacing one with the other. Logged `is_click` and the documented valid-play rule also differ on 21,734 / 4,825 / 5,738 rows; this is not treated as a data error because the authors define `is_click` differently across interfaces.

`play_time_ms > duration_ms` occurs in 193,736 / 44,874 / 74,841 rows respectively. These are retained, not assumed to be corrupt: watch ratio is emitted both uncapped and capped at 1.0 so later experiments can choose deliberately. Duration quantiles (min, p50, p90, p99, max), in milliseconds:

| Source | `duration_ms` | `play_time_ms` |
| --- | --- | --- |
| Standard early | 0, 70,233, 235,766, 420,483, 1,177,720 | 0, 4,970, 69,752, 213,008, 964,774 |
| Standard late | 0, 69,708, 253,833, 457,360, 1,177,720 | 0, 4,674, 62,398, 206,464, 898,147 |
| Randomized | 0, 76,833, 232,966, 507,666, 1,177,720 | 0, 2,091, 12,996, 91,272, 1,023,809 |

The source `date` and `time_ms` disagree with a Shanghai-local rendering for 9,210 / 2,716 / 8,627 rows. Both source fields are preserved; `time_ms` alone determines event ordering and split membership, while the original `date` is used as the logged event-date feature. This discrepancy is reported rather than corrected by assuming a timezone convention.

## Pipeline outputs and feature definitions

Run `SPARK_LOCAL_IP=127.0.0.1 python -m honestfeed.data` from the repository root after extraction. The pipeline uses local Spark and writes ignored, reproducible outputs under `data/processed/`:

- `interactions/normal/` and `interactions/randomized/`, each partitioned by `split` in Parquet.
- `user_features/` and `video_features/` as Parquet side tables.
- `data_quality_report.json`, containing source profiles, duplicate/missing counts, signal rates, daily/tab counts, cutoff values, and output row counts.

Interaction outputs retain IDs, source fields, `exposure_type`, `source_log`, `date`, `hourmin`, `time_ms`, and `duration_ms`. Added non-label features are `event_date` (parsed source date), `event_hour` (the leading hour component of `hourmin`), `duration_seconds`, `watch_ratio`, and `capped_watch_ratio`. The raw `hourmin` is retained because its detailed encoding is not fully specified by the docs.

All same-row outcomes are named `label_*`: logged feedback (`label_is_click`, `label_is_like`, `label_is_follow`, `label_is_comment`, `label_is_forward`, `label_is_hate`, `label_long_view`, `label_is_profile_enter`), raw `label_watch_time_ms`, plus `label_completion`, `label_valid_play`, and `label_duration_engaged`. Completion means play time at least the positive duration. Valid play follows the authors' rule (`play_time_ms >= duration_ms` for durations at most 7,000 ms; otherwise `play_time_ms > 7,000 ms`). Duration-engaged follows the documented long-view rule (at most 18,000 ms: play at least duration; longer: play at least 18,000 ms). These two derived labels are null for zero duration. The observed `long_view` is retained separately as `label_long_view`; its mismatches with the derived rule are recorded above.

Historical features are `user_history_count`, `user_history_engagement_rate`, `user_history_watch_ratio`, and the analogous `video_history_*` fields. Spark range windows end at `time_ms - 1`, so only strictly earlier timestamps contribute. Events tied at the current timestamp are excluded together; later events cannot affect an earlier row. Histories are partitioned by exposure group. Counts are zero when no history exists; history rates remain null until prior values exist.

User features are a separately written snapshot table with numeric/categorical source fields, per-field missing indicators, and `follow_fan_ratio`. Video features are a separately written table from basic metadata with duration seconds, aspect ratio, tag count, and parsed upload date. Neither snapshot table is joined into interaction rows: the source does not give point-in-time availability for these snapshots, so doing so could introduce temporal leakage. Monthly `video_features_statistic_pure.csv` is profiled but not transformed into model inputs or joined, because it has no row-level as-of timestamp and may include future behavior.

## Chronological split and exposure evaluation

The shared boundaries are 70% and 85% of elapsed timestamp span from the minimum to maximum `time_ms` in the overlapping standard-late and randomized logs. The older standard-only log necessarily falls in training. Boundaries are label-independent and shared across exposure groups; the current values are 1,651,583,421,545 ms (2022-05-03 UTC date) and 1,651,804,276,054 ms (2022-05-06 UTC date). Split predicates are train `time_ms <= train_cutoff`, validation `train_cutoff < time_ms <= validation_cutoff`, and test `time_ms > validation_cutoff`.

| Exposure | Train | Validation | Test | Total after exact deduplication |
| --- | ---: | ---: | ---: | ---: |
| Normal | 1,338,902 | 36,599 | 39,121 | 1,414,622 |
| Randomized | 641,975 | 249,785 | 294,289 | 1,186,049 |

Row proportions differ substantially even with shared calendar-time boundaries: the randomized log's event volume increases later, while the normal data includes a large early training-only period. Do not compare metrics without reporting support, calendar window, user/item coverage, and uncertainty; the normal holdout is much smaller. Random intervention supports a useful exposure-bias comparison, but this dataset does not provide logged propensity values in these CSVs. A comparison is not automatically a causal estimate or unbiased policy value. A later evaluation must define the target population and candidate eligibility, verify intervention/randomization assumptions, account for time and policy differences, and avoid combining the exposure groups by default. No propensity-weighted or causal metric is computed in this phase.

The pipeline uses timestamp order and point-in-time interaction history, but does not claim that the un-timestamped user/video side snapshots are safe for temporal modeling. No models have been trained.

The authors separately list supplementary caption and video-category CSVs on a newer Zenodo record. They are not part of the six-file Pure archive and are not needed for this phase.

## Compute and implementation constraints

The official docs do not specify a minimum CPU, RAM, GPU, or local runtime. The Pure data volume and candidate pool are modest enough for laptop-scale experiments; Spark can run in local mode and model development does not require a GPU. Treat that as a practical assessment, not an official hardware guarantee. Training a deep retrieval model may be slower on CPU. PySpark requires a compatible Java runtime; this workstation is Apple Silicon with Java 11 available. Do not move to the 1K/27K variants for the interview demo unless there is a concrete need: their storage and processing requirements rise substantially.

The project dependency environment adds disk use beyond the dataset. The workstation had about 4.1 GiB free before setup and 3.5 GiB after creating the environment and extracting the archive. Leave additional room for checkpoints and generated indexes. We have not measured model training time or memory use, and will not present estimates as benchmark results.

## Sources

- [Authors' dataset site and schema](https://kuairand.com/)
- [Authors' GitHub repository and documentation license](https://github.com/chongminggao/KuaiRand)
- [Zenodo record API (metadata, license, file size, checksum, status)](https://zenodo.org/api/records/10439422)
- [Original paper](https://arxiv.org/abs/2208.08696)
