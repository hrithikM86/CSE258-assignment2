# Amazon Beauty: EDA and feature justification

**Retrospective dataset audit and presentation figures.** Branch `vanshik-eda`; no model retraining, data resplitting, or embedding generation. All ten supplied lecture screenshots were reviewed. This report addresses basic dataset properties, meaningful phenomena, missing/noisy information, feature hypotheses, and split validity; it does not replace the full modeling/literature/results sections of the assignment.

## Dataset and provenance

The project uses Amazon Beauty **2014 5-core**: **198,502 reviews, 22,363 users, 12,101 products**. Reviews are observational feedback, not a complete purchase or exposure log. The [dataset provider](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) describes reviews and catalog metadata and lists the Beauty 5-core subset as 198,502 records. Our actual subset dates are measured locally, not copied from the date range of the complete Amazon collection. The 5-core selection excludes many low-activity users/products and limits generalization beyond this benchmark.

The raw review checksum, six prepared CSV checksums, exact stable-order split replay, ID/rating ranges, unique user–item pairs, 5-core property, boundary flags, metadata coverage, and frozen vector masks/norms were verified. Required raw fields have zero missing values and the prepared rows have zero repeated user–item pairs. This does not certify absence of bots, selection bias, or semantic noise. Full checks and hashes are in `statistics.json`.

**Scope:** training distributions support feature discussion; held-out plots are labeled descriptive audits. Existing test results were already known. No figures or subgroup findings were used to refit or retune models.

## User histories

![User histories](figures/01_user_histories.png)

The training history median is **4 reviews**, the 90th percentile is 12, and the maximum is 202. A 50-step context covers 99.39% of validation users in full and retains 97.43% of available training next-item positions. Thus compact sequence models and CF/BPR controls are reasonable hypotheses for this sparse setting. The 50-step choice originally came from the SASRec setup; this retrospective distribution is consistent with it, not evidence that EDA originally selected it. Longer histories still exist; the CCDF includes the complete tail.

## Product popularity

![Product popularity](figures/02_product_popularity.png)

Only **0.0568%** of possible training user–product pairs are observed. The most frequent 20% of catalog products account for **60.39%** of training interactions; training-frequency Gini is 0.533. This supports a popularity sanity check, personalized CF/BPR comparisons, and head/tail reporting. Frequency bands are defined on training only; held-out target shares are descriptive audits. Full-corpus 5-core filtering does not guarantee training coverage after splitting: **33 products have no training positives**, while 51 validation and 138 test targets concern such items. They remain in evaluation. No power-law fit, debiasing effect, or exposure propensity is inferred.

## Ratings and historical feedback

![Ratings and historical feedback](figures/03_ratings.png)

Training ratings average **4.198 stars**; **57.59%** are five-star. Yet the task predicts the next *reviewed* item, not its star rating or whether the user liked it. **19.60%** of users give only five-star ratings within training, while other users have different styles. This motivates testing historical star embeddings and available-history rating proportions. The transition heatmap uses training pairs on strictly increasing dates only; repeated-timestamp pairs are excluded because order is ambiguous. Target ratings and target review text are never permissible input features. Transition associations do not establish next-item predictiveness.

## Text availability and metadata

![Text availability and metadata](figures/04_text_availability.png)

The raw metadata reconstruction matches the frozen embedding mask exactly. **11,163 products have title and description**, 931 have title only, and 7 have neither. The existing normalized **384-dimensional MiniLM** vectors cover **99.9422%** of catalog products, including **all 33 training-unseen products**. This makes text projection and semantic-neighbor hypotheses feasible without generating embeddings. Missing/padding rows are zero and masks are preserved. Short titles and varied description lengths show that coverage is not uniform information quality. Metadata lacks version/publication timestamps, so historical availability at each review date cannot be proved. Semantically similar unobserved products are not verified dislikes; false negatives remain a plausible concern, not a measured cause of sampling failure.

## Timestamp ties and uncertainty

![Timestamp ties and uncertainty](figures/05_timestamp_ties.png)

**14,360/22,363 users (64.21%)** have a tie at one or both holdout boundaries; **8,003** have neither. **43.39%** of adjacent training reviews have equal timestamps. All recorded epoch timestamps occur at UTC midnight: the stored data supports date-level resolution, not intraday purchase order. Stable raw-file order is a reproducible tie-break, not ground-truth chronology. Dropping all tied users would materially change the cohort; the no-tie analysis is therefore a sensitivity report alongside the predeclared all-user metric. Its different history-length distribution means it is not a randomized control. Boundary-tie uncertainty is distinct from within-training ties.

## Calendar coverage and split policy

![Calendar coverage and split policy](figures/06_calendar_and_split.png)

The local review subset spans **2002-06-12 to 2014-07-23 UTC**. Monthly volume and split composition are shown separately because early years have far fewer records. The saved policy assigns each user’s last review to test and penultimate to validation, retaining 153,776 training, 22,363 validation, and 22,363 test events. The audit replayed the entire split from original raw timestamps and raw-file order and obtained an exact match. Validation queries use training history; test queries add validation. BPR user factors remain training-only and validation enters filtering. Dates overlap across users and across splits, so this is a next-review benchmark—not a strict global-calendar deployment simulation. No split was changed after examining outcomes.

## Feature justification and existing ablations

![Feature justification and existing ablations](figures/07_feature_justification.png)

Sparse histories motivate compact ID/sequence models and credible CF/BPR baselines; uneven product support motivates popularity and frequency analysis; broad catalog text coverage permits frozen text features; historical rating variation motivates numerical-feedback context. The final panel quotes the existing corrected-suite seed-42 test results without refitting: text plus ratings leads recorded all-user test metrics, but text alone had the higher feature-model validation NDCG. Text-only NDCG declines on the no-boundary-tie subset, so its benefit is population-dependent. Semantic sampling underperforms uniform gSASRec; EDA feasibility does not prove an effective sampler. The plotted changes are descriptive model comparisons, not confidence intervals, causal effects, or significance tests. These EDA plots were prepared after those runs and must not be presented as preregistered feature selection.

## Feature and leakage checklist

| Observed evidence | Feature or policy | Valid use / limitation |
|---|---|---|
| Short, sparse histories | Item IDs, positions; compact sequence model; CF/BPR controls | Sequence truncation is explicit; IDs/parameters fit training only |
| Uneven product counts | Popularity baseline; frequency subgroups | Counts come from training; popularity is not a propensity or fairness estimate |
| Near-complete catalog text | Frozen text projection; semantic sampling hypothesis | Preserve mapping/mask; no target review text; historical metadata timing is unknown |
| Rating-style variation | Historical star embeddings and prefix rating proportions | Use input-history ratings only; target stars remain hidden |
| Day-level timestamp ties | Stable raw-order tie break; no-tie sensitivity cohort | Reproducible ordering does not recover latent order; no-tie cohort is not random |
| Multiple observed periods | Per-user last-two split and fixed shared evaluator | Full catalog/filtering retained; not a global-time forecasting split |

## Lecture-image coverage

| Supplied slide topic | Where addressed | Status |
|---|---|---|
| Dataset size, entries, ratings, time period | Provenance + figures 1, 3, 6 | Completed from local data |
| Exploratory phenomena | Figures 1–6: joint, conditional, cumulative and cohort views | Completed; no ornamental projections |
| EDA justifies features / preprocessing | Figure 7 + feature/leakage table | Hypotheses distinguished from ablation evidence |
| Relevant course models and evaluation | Existing CF/BPR/FPMC/FM and corrected-suite reports; feature discussion | EDA links to completed models; no new model claim |
| Noise, missingness, scaling, validity | Audit assertions, sparse counts, text masks, ties, split caveats | Completed within observable fields |
| Significant predictions | Existing results are single-seed; no EDA significance claim | Additional seeds/inference remain separate work |
| Related literature / dataset provenance | Provider, SASRec and gSASRec references below | Full related-work presentation is separate |
| Which representations worked | Figure 7 quotes corrected-suite ablations | Retrospective single-seed comparison |
| Peer grading and final deliverables | Executed EDA notebook and self-contained HTML | EDA section only; not the final whole-project workbook/video |

## Reproduce and use

From the repository root with the uv-managed `.venv`:

```sh
uv pip install --python .venv/bin/python -r eda/vanshik/requirements-lock.txt
.venv/bin/python -m eda.vanshik.analyze
.venv/bin/python -m eda.vanshik.figures
.venv/bin/python -m eda.vanshik.publish
.venv/bin/python -m eda.vanshik.verify
```

Source data must already be restored using the project README. The script never calls preprocessing, embedding generation, or a trainer. PNGs are 3520×1980 pixels (220 dpi); PDF and SVG are vector exports. `eda_figures.pdf` combines the seven figures. `eda_report.ipynb` is executed in the isolated project kernel; `eda_report.html` embeds the figures and runs offline. Aggregate CSV tables and numeric statistics support every plot. `reference_checklist.json` records the ten supplied screenshot basenames/hashes without copying the instructor’s images into the repository. Colors: cobalt, vermilion, chartreuse, raspberry and ochre on warm paper; markers, text, counts and labels supplement color.

The final whole-project submission still requires integration with the modeling/results/literature notebook sections and the recorded presentation. This EDA does not invent confidence intervals, purchase timestamps, calibration results, or causal feature effects.

## References

- [Amazon product data and 2014 Beauty subset](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html).
- [SASRec](https://arxiv.org/abs/1808.09781): sequential-model and per-user holdout reference.
- [gSASRec](https://arxiv.org/abs/2308.07192): negative-sampling/calibration background; nonuniform mixtures retain no established exact guarantee here.
- Existing project evidence: `preprocess.py`, `build_item_embeddings.py`, `gsasrec_suite/README.md`, and `runs/gsasrec_suite/{all_users,without_boundary_ties}.csv`.
