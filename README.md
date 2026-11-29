# CSE 258 Assignment 2

Predict the next reviewed Amazon Beauty product using sequential models and lecture benchmarks. The active SASRec family uses one corrected backbone in `gsasrec_suite/`, with matched training settings for comparisons of negative budgets, gBCE, product text, ratings, and semantic sampling.

## Models and ownership

| Model | Description | Owner | Reference |
|---|---|---|---|
| SASRec controls | Shared item embeddings and causal attention; BCE with 1 or 32 negatives | Vanshik / shared comparison | [Paper](https://arxiv.org/abs/1808.09781) |
| gSASRec | Same backbone, 32 negatives and gBCE | Hrithik | [Paper](https://arxiv.org/abs/2308.07192) |
| gSASRec + text | Adds projected frozen catalog text to history inputs | Hrithik | [Model](gsasrec_suite/features.py) |
| gSASRec + text + ratings | Also adds historical star-rating embeddings | Hrithik | [Model](gsasrec_suite/features.py) |
| Semantic samplers | Fixed mixture, curriculum, and confidence-adaptive negatives | Vanshik | [Sampler](gsasrec_suite/semantic.py) |
| Item-based CF | Jaccard product similarities | Vanshik | [Recommendation slides](slides/recommendation.pdf) |
| BPR matrix factorization | Learned user–product ranking factors | Vanshik | [Recommendation slides](slides/recommendation.pdf) |
| FPMC | User preferences plus latest-product transitions | Hrithik | [Temporal slides](slides/temporal.pdf) |
| Factorization machine + text + ratings | Pairwise interactions of IDs, text and historical rating proportions | Hrithik | [Content and structure slides](slides/content%20and%20structure.pdf) |

## Corrected-backbone results — seed 42

All models use full-catalog evaluation, previously observed-product filtering, and the same saved data split. Checkpoints were selected by validation NDCG@10 before test evaluation. Bold values mark each table's column maximum. The uniform-control row reuses the gSASRec baseline checkpoint.

### SASRec family — all 22,363 users

| Model | Epoch | Val Recall@10 | Val NDCG@10 | Test Recall@10 | Test NDCG@10 |
|---|---:|---:|---:|---:|---:|
| SASRec (1 negative, BCE) | 66 | 0.068282 | 0.035276 | 0.050753 | 0.025249 |
| SASRec (32 negatives, BCE) | 66 | 0.099674 | 0.055917 | 0.076734 | 0.042522 |
| gSASRec | 64 | 0.104548 | 0.058471 | 0.079506 | 0.042350 |
| gSASRec + text | 99 | **0.108304** | **0.060914** | 0.082592 | 0.044447 |
| gSASRec + text + ratings | 93 | 0.106560 | 0.060827 | **0.083933** | **0.045469** |
| gSASRec uniform control (same baseline run) | 64 | 0.104548 | 0.058471 | 0.079506 | 0.042350 |
| gSASRec + fixed semantic mixture | 79 | 0.067835 | 0.038766 | 0.056477 | 0.032502 |
| gSASRec + curriculum sampling | 53 | 0.069132 | 0.038738 | 0.056656 | 0.032438 |
| gSASRec + confidence-adaptive sampling | 66 | 0.085096 | 0.049357 | 0.068193 | 0.039130 |

```mermaid
xychart-beta
    title "Corrected SASRec family — test NDCG@10"
    x-axis ["SASRec", "BCE32", "gSASRec", "+text", "+text/ratings ★", "Fixed", "Curriculum", "Confidence"]
    y-axis "NDCG@10" 0 --> 0.05
    bar [0.025249, 0.042522, 0.042350, 0.044447, 0.045469, 0.032502, 0.032438, 0.039130]
```

### Lecture benchmarks — all 22,363 users

| Model | Val Recall@10 | Val NDCG@10 | Test Recall@10 | Test NDCG@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.016322 | 0.007941 | 0.011403 | 0.005416 |
| Item-based CF — Jaccard | 0.072218 | 0.042517 | 0.056611 | **0.032962** |
| BPR matrix factorization | 0.037294 | 0.019380 | 0.024192 | 0.011652 |
| FPMC | **0.085990** | **0.050733** | **0.058445** | 0.032432 |
| Factorization machine + text + ratings | 0.037070 | 0.018057 | 0.027411 | 0.013375 |

```mermaid
xychart-beta
    title "Lecture benchmarks — test NDCG@10"
    x-axis ["Popularity", "Jaccard CF ★", "BPR", "FPMC", "FM + features"]
    y-axis "NDCG@10" 0 --> 0.035
    bar [0.005416, 0.032962, 0.011652, 0.032432, 0.013375]
```

**Text plus ratings achieved the highest test Recall@10 (0.083933) and NDCG@10 (0.045469) among the recorded models.** Relative to corrected gSASRec, that is +5.6% recall and +7.4% NDCG. Text alone had the highest validation NDCG, so validation-based selection among feature versions would select text. More negatives explain much of the improvement over the one-negative control. gBCE added recall over BCE32 with a small test-NDCG decrease. All semantic samplers scored below uniform gSASRec.

The earlier weak gSASRec results came from a different backbone and training setup. Correcting the backbone, initialization, optimizer and training budget together substantially improved performance; these runs do not isolate which change caused the earlier weakness. Results use one seed and remain exploratory because earlier test results motivated the follow-up analysis. Additional seeds and controlled ablations are needed for robust conclusions.

### Secondary results — 8,003 users without boundary ties

| Model | Epoch | Val Recall@10 | Val NDCG@10 | Test Recall@10 | Test NDCG@10 |
|---|---:|---:|---:|---:|---:|
| SASRec (1 negative, BCE) | 66 | 0.044358 | 0.022776 | 0.036236 | 0.017392 |
| SASRec (32 negatives, BCE) | 66 | 0.070474 | 0.036832 | 0.056479 | 0.031104 |
| gSASRec | 64 | 0.076471 | 0.040180 | 0.058603 | 0.030527 |
| gSASRec + text | 99 | **0.077846** | **0.041640** | 0.058478 | 0.029895 |
| gSASRec + text + ratings | 93 | 0.076346 | 0.040991 | **0.063476** | **0.032733** |
| gSASRec uniform control (same baseline run) | 64 | 0.076471 | 0.040180 | 0.058603 | 0.030527 |
| gSASRec + fixed semantic mixture | 79 | 0.054230 | 0.028880 | 0.048107 | 0.025158 |
| gSASRec + curriculum sampling | 53 | 0.056354 | 0.028144 | 0.044733 | 0.022561 |
| gSASRec + confidence-adaptive sampling | 66 | 0.060727 | 0.032676 | 0.049356 | 0.025663 |

| Lecture benchmark | Test Recall@10 | Test NDCG@10 |
|---|---:|---:|
| Popularity | 0.009371 | 0.004578 |
| Jaccard CF | 0.033612 | 0.017600 |
| BPR | 0.017119 | 0.008150 |
| FPMC | **0.037611** | **0.019254** |
| FM + text + ratings | 0.023241 | 0.011256 |

[Suite reports and logs](runs/gsasrec_suite/) include configurations, epoch metrics, checkpoint selection hashes, and both result tables. [Course baseline reports](course_baselines/results/seed42/results.json) and [FPMC](runs/fpmc/test_results.txt)/[FM](runs/factorization_machine/test_results.txt) outputs record the lecture comparisons. Large suite checkpoints stay local. Superseded implementations and their results remain recoverable from Git history before this cleanup.

## Shared data

Amazon Beauty 2014 5-core contains 198,502 reviews, 22,363 users and 12,101 products. The audit found no invalid required fields, duplicate rows or repeated user–product pairs. Every reviewed product has metadata. [Dataset source](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html)

- `inspect_data.py` audits inputs and ties. `preprocess.py` sorts by timestamp, retaining raw-file order for ties, and holds out the last two interactions per user. Counts are 153,776 train, 22,363 validation and 22,363 test.
- `build_item_embeddings.py` encodes product titles and descriptions with MiniLM. The shared matrix is `(12102, 384)`, indexed by item ID. Row 0 is padding; seven missing-text products have zero vectors and a false text mask.
- Validation uses training history. Test adds the validation interaction and its rating where applicable. BPR's learned factors stay training-only, with validation products added to filtering.
- Ties cross a split boundary for 14,360 users; the true order within a timestamp is unknown. All 51 training-unseen validation and 138 training-unseen test targets are retained.

The suite is self-contained. Lecture benchmarks use model-independent loaders, ranking, metrics and checksum functions in `shared/`.

## How to run

Run from the repository root with the existing virtual environment active. For a fresh environment and checkout:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -r course_baselines/requirements.txt
cat data/beauty_5core_bundle_parts/part-aa data/beauty_5core_bundle_parts/part-ab | tar -xzf -
```

The lock records the original Mac environment. Extract data into a fresh checkout or preserve existing local files first. Use the saved split and item mapping for every experiment.

### Complete SASRec family

```sh
bash gsasrec_suite/run_all.sh
```

The runner smoke-checks eight unique modes, trains them sequentially, freezes validation-selected checkpoints, evaluates all on test, and writes combined reports. Shared settings are 50 dimensions, length 50, two blocks, one head, dropout 0.5, Adam lr 0.001 with betas `(0.9, 0.98)`, batch 128, maximum 201 epochs, patience 20, seed 42 and four CPU threads.

Text/rating features modify history inputs; candidate scoring uses the shared item table. Negatives exclude all training-observed products in every arm. Semantic modes filter the top 100 text neighbors by that eligibility, use up to 50% semantic draws, and fall back to uniform for missing pools. The curriculum and confidence rules have three warmup epochs. Unchanged gBCE under nonuniform sampling and user-specific exclusions has no established exact calibration guarantee. Details are in [the suite guide](gsasrec_suite/README.md).

Output folders must be new. For another seed or rerun:

```sh
bash gsasrec_suite/run_all.sh --seed 43 --output runs/gsasrec_suite_seed43
python -m gsasrec_suite.compare
```

The comparison command above displays the default seed-42 output. For another output, pass `--output` and `--seed` to it. Reports are `comparison.md`, `comparison.json`, `all_users.csv`, and `without_boundary_ties.csv`. Each mode saves its selected `best.pt`. To evaluate a local checkpoint:

```sh
python -m gsasrec_suite.experiment --checkpoint runs/gsasrec_suite/text_rating_seed42/best.pt --split validation
python -m gsasrec_suite.experiment --checkpoint runs/gsasrec_suite/text_rating_seed42/best.pt --split test
```

### Popularity, item-based CF and BPR

```sh
python -m course_baselines.run --run-dir runs/course_baselines/reproduce_seed42 --seed 42
python -m course_baselines.evaluate --model item_cf --checkpoint course_baselines/results/seed42/item_cf.npz --split test
python -m course_baselines.evaluate --model bpr --checkpoint course_baselines/results/seed42/bpr.pt --split test
```

The first command fits the models, selects settings on validation and evaluates on test. It requires a new output directory. The remaining commands reuse published checkpoints; keep the CF JSON sidecar beside its NPZ file.

### FPMC and feature-aware factorization machine

```sh
python -m fpmc.train --epochs 50 --patience 5 --seed 42 --checkpoint runs/fpmc/best_50ep.pt
python -m fpmc.evaluate --checkpoint runs/fpmc/best_50ep.pt
python test_benchmarks.py --model fpmc --checkpoint runs/fpmc/best_50ep.pt

python -m factorization_machine.train --epochs 50 --patience 5 --seed 42 --checkpoint runs/factorization_machine/best_50ep.pt
python -m factorization_machine.evaluate --checkpoint runs/factorization_machine/best_50ep.pt
python test_benchmarks.py --model factorization_machine --checkpoint runs/factorization_machine/best_50ep.pt
```

The FM uses chronological prefix features for training, and its evaluator precomputes candidate terms. Choose fresh checkpoint paths to preserve earlier local runs. For new experiments, freeze settings using validation before inspecting test results.
