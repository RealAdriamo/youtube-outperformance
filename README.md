
# YouTube Outperformance — BUSI 405

An interactive business analytics project investigating what factors are associated with YouTube videos outperforming their channel's typical performance. The project combines YouTube Data API collection, exploratory analysis, feature engineering, machine learning, and a Streamlit dashboard.

## Project objectives

- Collect and process publicly available YouTube video data.
- Develop a channel-relative measure of video performance.
- Identify video characteristics associated with outperformance.
- Develop and refine predictive models.
- Translate the results into interactive tools for content analysis and review prioritization.

## Getting started

Python 3.11–3.13 is recommended. From the project root, install the dependencies and launch the dashboard:

```bash
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

The collected datasets, trained models, and generated results are included. An API key and retraining are not required to launch the dashboard.

The standalone dashboard is available at `dashboard/report.html` and can be opened directly in a browser.

## Dataset

Data was collected using the YouTube Data API on September 10, 2026.

| Metric | Value |
|---|---:|
| Configured channels | 40 |
| Retained channels | 34 |
| Eligible videos | 3,998 |
| Balanced analytical sample | 1,730 |
| Breakouts in balanced sample | 196 |
| Validation videos | 289 |
| Test videos | 352 |
| Expanded training rows | 2,671 |
| Final refit rows | 3,308 |

Eligible videos are 90–730 days old, at least three minutes long, and from channels with at least 20 eligible videos. The balanced sample contains a maximum of 60 videos per channel.

## Outperformance measure

The outperformance ratio compares a video's views with its channel's median views:

```text
Outperformance ratio = video views / channel median views
Outperformance score = log2(outperformance ratio)
```

| Ratio | Log2 score | Interpretation |
|---:|---:|---|
| 0.5 | -1 | Half of typical performance |
| 1.0 | 0 | Typical performance |
| 2.0 | 1 | Twice typical performance |
| 4.0 | 2 | Four times typical performance |

A breakout is a video with an outperformance ratio of at least 2.0.

## Streamlit dashboard

| Page | Functionality |
|---|---|
| Executive overview | Dataset statistics, relative performance distribution, and raw views comparison |
| Video explorer | Filter videos by creator, content category, duration, and title; explore and export results |
| Content patterns | Group medians, breakout rates, and channel-bootstrap intervals |
| Model evaluation | Three-stage model comparison, prediction scatter plots, distributions, calibration, and feature importance |
| Breakout prioritization | Breakout scores, ranked review queues, and review-budget analysis |
| Scenario lab | Compare alternative titles, durations, and descriptions using the refined metadata model |
| Methodology | Data preparation, feature engineering, chronological partitions, and evaluation procedures |

## Model development

The project developed through three main stages:

| Model | R² | MAE |
|---|---:|---:|
| Initial random forest | 0.050 | 0.619 |
| Refined metadata ensemble | 0.181 | 0.602 |
| Engagement estimator (post-publication) | 0.825 | 0.256 |

### Initial random forest

Uses engineered metadata such as video duration, title length, capitalization, and publishing time. This establishes the original predictive benchmark.

### Refined metadata ensemble

Expands the training dataset and incorporates TF-IDF text representations, creator-specific vocabulary, channel-relative feature interactions, nonlinear age terms, ridge regression, and gradient-boosted decision trees (CatBoost). The final blend is selected using chronological validation results.

### Engagement estimator

Incorporates channel-relative likes and comments alongside metadata using CatBoost. It estimates relative view performance from engagement observed at the same cumulative snapshot after publication.

## Evaluation methodology

Videos are partitioned chronologically within each channel. Earlier videos are used for training and validation, and the latest sampled videos form the 352-video test set used throughout the project iterations.

The initial model uses full-library channel medians. The refined metadata and engagement models use channel reference medians calculated from training rows. Metadata-only inputs exclude views, likes, comments, and outcome labels. All outcomes are cumulative counts from the September 10 snapshot at varying video ages.

Evaluation includes R², MAE, RMSE, prediction spread, calibration by predicted-performance group, and grouped permutation importance. Scenario estimates use validation residual quantiles to construct approximate prediction ranges.

## Key findings

- Title wording, duration, and description/tag features were the most influential feature groups in the earlier metadata ensemble.
- The refined metadata ensemble improved R² to 0.181 and MAE to 0.602.
- Adding observed engagement produced an R² of 0.825 and MAE of 0.256 on the post-publication estimation task.
- Breakout classification achieved a ROC AUC of approximately 0.705.
- Reviewing the 36 highest-ranked test videos captured 10 of 27 actual breakouts, with approximately 3.62 times the precision of random selection.

The results support content exploration, hypothesis generation, and prioritization of videos for further review.

## Reproducing the analysis

To regenerate the original advanced modeling outputs, diagnostic experiments, final regression models, and supporting analysis:

```bash
python src/advanced.py
python src/regression_upgrade.py
python src/kernel_experiment.py
python src/engagement_upgrade.py
python src/temporal_upgrade.py
python src/semantic_upgrade.py
python src/insights.py
python src/build_report.py
python src/scenario.py
python -m unittest discover -s tests -v
```

The semantic experiment uses 48-dimensional latent topic representations of titles, descriptions, and tags, along with earlier-published video similarity, novelty, and upload-frequency features. Its outputs are retained as experimental results.

## Fresh data collection

To collect a separate dataset of later videos, create a `.env` file in the project root containing:

```env
YOUTUBE_API_KEY=your_api_key_here
```

Run:

```bash
python src/collect_extensions.py fresh
```

The collector saves eligible videos to a timestamped CSV under `data/fresh/` and prints the observation timestamp. Evaluate the frozen metadata models using the new CSV and that timestamp:

```bash
python src/fresh_evaluation.py PATH_TO_CSV --snapshot-date SNAPSHOT_TIMESTAMP
```

The evaluator requires at least 30 eligible new videos from previously included channels and writes results to `outputs/fresh/`.

## Project organization

- `config/` — channel selection and collection configuration.
- `data/` — original, processed, and fresh datasets.
- `src/` — collection, cleaning, feature engineering, model training, analysis, and scenario scoring.
- `dashboard/` — Streamlit application and standalone report.
- `notebooks/` — data validation, exploration, and modeling notebooks.
- `outputs/` — evaluation metrics, predictions, charts, trained models, and split manifests.
- `tests/` — automated analytical and model tests.
- `FINAL_FINDINGS.md` — project findings and business interpretation.
- `requirements.txt` — Python dependencies.
