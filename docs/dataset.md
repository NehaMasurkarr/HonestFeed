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

The authors separately list supplementary caption and video-category CSVs on a newer Zenodo record. They are not part of the six-file Pure archive and are not needed for this phase.

## Compute and implementation constraints

The official docs do not specify a minimum CPU, RAM, GPU, or local runtime. The Pure data volume and candidate pool are modest enough for laptop-scale experiments; Spark can run in local mode and model development does not require a GPU. Treat that as a practical assessment, not an official hardware guarantee. Training a deep retrieval model may be slower on CPU. PySpark requires a compatible Java runtime; this workstation is Apple Silicon with Java 11 available. Do not move to the 1K/27K variants for the interview demo unless there is a concrete need: their storage and processing requirements rise substantially.

The project dependency environment adds disk use beyond the dataset. The workstation had about 4.1 GiB free before setup and 3.5 GiB after creating the environment and extracting the archive. Leave additional room for checkpoints and generated indexes. We have not measured model training time or memory use, and will not present estimates as benchmark results.

## Sources

- [Authors' dataset site and schema](https://kuairand.com/)
- [Authors' GitHub repository and documentation license](https://github.com/chongminggao/KuaiRand)
- [Zenodo record API (metadata, license, file size, checksum, status)](https://zenodo.org/api/records/10439422)
- [Original paper](https://arxiv.org/abs/2208.08696)
