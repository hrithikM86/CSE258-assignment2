# CSE 258 Assignment 2

We predict the next product a user will review using Amazon Beauty 2014 5-core reviews. We compare SASRec-family models with lecture benchmarks and investigate product text, historical ratings, and semantic negative sampling.

## Models

| Model | Description | Owner | Reference |
|---|---|---|---|
| SASRec | Causal self-attention over product histories | Vanshik | [Paper](https://arxiv.org/abs/1808.09781) |
| gSASRec | SASRec-style backbone trained with 32 negatives and gBCE | Hrithik | [Paper](https://arxiv.org/abs/2308.07192) |
| gSASRec + text | Adds projected, frozen product text embeddings to history inputs | Hrithik | [Implementation](gsasrec_text/model.py) |
| gSASRec + text + ratings | Also adds embeddings of historical star ratings | Hrithik | [Implementation](gsasrec_text_rating/model.py) |
| gSASRec sampling variants | Uniform control, fixed semantic mixture, epoch curriculum, and confidence-adaptive sampling | Vanshik | [Experiment report](gsasrec_adaptive/README.md) |
| Item-based CF | Sums Jaccard similarities to previously reviewed products | Vanshik | [Recommendation slides](slides/recommendation.pdf) |
| BPR matrix factorization | Learns personalized user–product ranking factors | Vanshik | [Recommendation slides](slides/recommendation.pdf) |
| FPMC | Combines user preferences with the latest product's transition score | Hrithik | [Temporal slides](slides/temporal.pdf) |
| Factorization machine + text + ratings | Learns pairwise feature interactions using IDs, product/history text, and historical rating proportions | Hrithik | [Content and structure slides](slides/content%20and%20structure.pdf) |
| Popularity | Ranks products by training review count | Shared reference | [Baseline report](course_baselines/README.md) |

## Results

These are seed-42 results from local Mac experiments. Checkpoints and settings were selected using validation NDCG@10 before test evaluation. All-user evaluation covers 22,363 users and the full 12,101-product catalog, filtering previously observed products. Bold numbers mark the best value in each column within its model family.

### SASRec family

| Model | Val Recall@10 | Val NDCG@10 | Test Recall@10 | Test NDCG@10 |
|---|---:|---:|---:|---:|
| **SASRec** | **0.064839** | **0.033872** | **0.051245** | **0.026014** |
| gSASRec | 0.016769 | 0.008701 | 0.011626 | 0.006171 |
| gSASRec + text | 0.017037 | 0.008330 | 0.012118 | 0.005911 |
| gSASRec + text + ratings | 0.018692 | 0.008792 | 0.013862 | 0.006455 |
| gSASRec uniform control — sampling experiment | 0.016813 | 0.008715 | 0.011626 | 0.006171 |
| gSASRec + fixed semantic mixture | 0.013102 | 0.006723 | 0.010419 | 0.005388 |
| gSASRec + curriculum sampling | 0.013683 | 0.007072 | 0.010508 | 0.005400 |
| gSASRec + confidence-adaptive sampling | 0.016590 | 0.008377 | 0.011716 | 0.006122 |

The uniform control has one additional validation hit relative to the original gSASRec run; its test scores match to the displayed precision. The cause of the validation difference remains unresolved.

The chart compares primary test NDCG@10. SASRec is the family winner.

```mermaid
xychart-beta
    title "SASRec family — test NDCG@10"
    x-axis ["SASRec ★", "gSASRec", "+ text", "+ text/ratings", "Uniform", "Fixed", "Curriculum", "Confidence"]
    y-axis "NDCG@10" 0 --> 0.03
    bar [0.026014, 0.006171, 0.005911, 0.006455, 0.006171, 0.005388, 0.005400, 0.006122]
```

### Lecture benchmarks

| Model | Val Recall@10 | Val NDCG@10 | Test Recall@10 | Test NDCG@10 |
|---|---:|---:|---:|---:|
| Popularity | 0.016322 | 0.007941 | 0.011403 | 0.005416 |
| Item-based CF — Jaccard | 0.072218 | 0.042517 | 0.056611 | **0.032962** |
| BPR matrix factorization | 0.037294 | 0.019380 | 0.024192 | 0.011652 |
| FPMC | **0.085990** | **0.050733** | **0.058445** | 0.032432 |
| Factorization machine + text + ratings | 0.037070 | 0.018057 | 0.027411 | 0.013375 |

The chart compares primary test NDCG@10. Jaccard CF is the family winner.

```mermaid
xychart-beta
    title "Lecture benchmarks — test NDCG@10"
    x-axis ["Popularity", "Jaccard CF ★", "BPR", "FPMC", "FM + features"]
    y-axis "NDCG@10" 0 --> 0.035
    bar [0.005416, 0.032962, 0.011652, 0.032432, 0.013375]
```

**Overall, Jaccard CF has the highest test NDCG@10 (0.032962), and FPMC has the highest test Recall@10 (0.058445).** Product co-occurrence and simple transitions may suit these short histories, but this explanation needs further analysis. The gSASRec implementations may be falling behind because of backbone, initialization, negative-sampling, and optimization choices. SASRec and gSASRec also use different dimensions, history limits, batch sizes, and stopping budgets. These results compare current configurations; additional seeds and matched-backbone experiments are needed to assess consistency and explain the gap.

### Secondary test results — 8,003 users without boundary ties

| Model | Recall@10 | NDCG@10 |
|---|---:|---:|
| Popularity | 0.009371 | 0.004578 |
| Item-based CF — Jaccard | 0.033612 | 0.017600 |
| BPR matrix factorization | 0.017119 | 0.008150 |
| FPMC | 0.037611 | 0.019254 |
| Factorization machine + text + ratings | 0.023241 | 0.011256 |
| SASRec | **0.037986** | **0.019449** |
| gSASRec | 0.008747 | 0.003943 |
| gSASRec + text | 0.009871 | 0.004608 |
| gSASRec + text + ratings | 0.010121 | 0.004737 |
| gSASRec uniform control | 0.008747 | 0.003943 |
| gSASRec + fixed semantic mixture | 0.008872 | 0.005465 |
| gSASRec + curriculum sampling | 0.008747 | 0.005183 |
| gSASRec + confidence-adaptive sampling | 0.008622 | 0.003946 |

Score sources include [SASRec results](sasrec/results/seed42.json), [sampling results](gsasrec_adaptive/results/comparison.json), [course benchmark results](course_baselines/results/seed42/results.json), and saved [FPMC](runs/fpmc/test_results.txt) and [FM](runs/factorization_machine/test_results.txt) test outputs. FPMC/FM validation values and the original feature-model results were reported from the local runs.

## Data and preprocessing

The shared data contains 198,502 reviews, 22,363 users, and 12,101 products. The audit found no invalid required fields, duplicate rows, or repeated user–product pairs. Metadata covers every reviewed product. [Dataset source](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html)

- `inspect_data.py` audits reviews, metadata coverage, duplicates, and timestamp ties.
- `preprocess.py` sorts each user's reviews by timestamp, retaining raw-file order for ties. It holds out the second-to-last review for validation and the last for test, producing 153,776 train, 22,363 validation, and 22,363 test reviews.
- `build_item_embeddings.py` encodes product titles and descriptions using MiniLM. The normalized embedding matrix has shape `(12102, 384)`, indexed by item ID. Row 0 is padding; seven products without text have zero vectors and `has_text=False`.
- Validation uses training history. Test query histories add the validation interaction, including its rating for rating-aware models. BPR's learned user factors stay fitted to training data; the validation item is added to its filtering.
- All 51 training-unseen validation targets and 138 training-unseen test targets are retained. Timestamp ties cross at least one split boundary for 14,360 users. The true ordering of those tied reviews is unknown.

Use the same saved splits, mappings, embeddings, and observed-item filtering for every experiment. See [PROJECT_PLAN.md](PROJECT_PLAN.md) and [lecture slides](slides/).

## How to run

Run commands from the repository root. Activate your existing environment, or create one:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -r course_baselines/requirements.txt

cat data/beauty_5core_bundle_parts/part-aa data/beauty_5core_bundle_parts/part-ab | tar -xzf -
```

The root lock records the original Mac environment. The archive restores raw data and the prepared split/embeddings. Extract into a fresh checkout or preserve existing local data first. Verify split hashes against `data/processed/beauty_5core/manifest.json`.

### SASRec

```sh
python -m sasrec.train --device cpu --seed 42 --run-dir runs/sasrec/reproduce_seed42
python -m sasrec.evaluate --checkpoint runs/sasrec/reproduce_seed42/best.pt --split validation
python -m sasrec.evaluate --checkpoint runs/sasrec/reproduce_seed42/best.pt --split test
```

A published checkpoint can also be evaluated directly:

```sh
python -m sasrec.evaluate --checkpoint sasrec/results/seed42_best.pt --split test
```

### gSASRec and feature extensions

```sh
python -m gsasrec.train --epochs 50 --patience 5 --seed 42 --checkpoint runs/gsasrec/best_50ep.pt
python -m gsasrec.evaluate --checkpoint runs/gsasrec/best_50ep.pt
python -m gsasrec.test --checkpoint runs/gsasrec/best_50ep.pt

python -m gsasrec.train --epochs 50 --patience 5 --seed 42 --text-embeddings data/processed/beauty_5core/item_text_embeddings.npz --checkpoint runs/gsasrec_text/best_50ep.pt
python -m gsasrec.evaluate --checkpoint runs/gsasrec_text/best_50ep.pt --text-embeddings data/processed/beauty_5core/item_text_embeddings.npz
python -m gsasrec.test --checkpoint runs/gsasrec_text/best_50ep.pt --text-embeddings data/processed/beauty_5core/item_text_embeddings.npz

python -m gsasrec_text_rating.train --epochs 50 --patience 5 --seed 42 --checkpoint runs/gsasrec_text_rating/best_50ep.pt
python -m gsasrec_text_rating.evaluate --checkpoint runs/gsasrec_text_rating/best_50ep.pt --text-embeddings data/processed/beauty_5core/item_text_embeddings.npz
python -m gsasrec.test --checkpoint runs/gsasrec_text_rating/best_50ep.pt --text-embeddings data/processed/beauty_5core/item_text_embeddings.npz
```

### Semantic negative sampling

Each run directory must be new. The loop runs all four sampling modes and evaluates each selected checkpoint.

```sh
for mode in uniform fixed curriculum confidence; do
  python -m gsasrec_adaptive.experiment --mode "$mode" --seed 42 --run-dir "runs/adaptive/reproduce_${mode}_seed42" &&
  python -m gsasrec_adaptive.evaluate_run --checkpoint "runs/adaptive/reproduce_${mode}_seed42/best.pt" --split validation &&
  python -m gsasrec_adaptive.evaluate_run --checkpoint "runs/adaptive/reproduce_${mode}_seed42/best.pt" --split test || break
done
```

Saved checkpoints are under `gsasrec_adaptive/results/checkpoints/`. For example:

```sh
python -m gsasrec_adaptive.evaluate_run --checkpoint gsasrec_adaptive/results/checkpoints/confidence_seed42.pt --split test
```

### Popularity, item-based CF, and BPR

This command fits popularity and CF, runs the BPR configuration grid, selects on validation, and evaluates the selected models on test. Use a new run directory.

```sh
python -m course_baselines.run --run-dir runs/course_baselines/reproduce_seed42 --seed 42
```

Re-evaluate the published CF and BPR checkpoints directly:

```sh
python -m course_baselines.evaluate --model item_cf --checkpoint course_baselines/results/seed42/item_cf.npz --split test
python -m course_baselines.evaluate --model bpr --checkpoint course_baselines/results/seed42/bpr.pt --split test
```

Keep the CF checkpoint's JSON sidecar beside its NPZ file.

### FPMC and feature-aware factorization machine

```sh
python -m fpmc.train --epochs 50 --patience 5 --seed 42 --checkpoint runs/fpmc/best_50ep.pt
python -m fpmc.evaluate --checkpoint runs/fpmc/best_50ep.pt
python test_benchmarks.py --model fpmc --checkpoint runs/fpmc/best_50ep.pt

python -m factorization_machine.train --epochs 50 --patience 5 --seed 42 --checkpoint runs/factorization_machine/best_50ep.pt
python -m factorization_machine.evaluate --checkpoint runs/factorization_machine/best_50ep.pt
python test_benchmarks.py --model factorization_machine --checkpoint runs/factorization_machine/best_50ep.pt
```

The FM uses chronological prefixes during training and the available query history during evaluation. Its optimized evaluator precomputes candidate terms and scores with matrix operations.

For new experiments, select settings and checkpoints on validation before invoking test commands. Several trainers overwrite their checkpoint path, so choose fresh paths to preserve earlier runs. Frozen text embeddings must match the item mapping used during training. Trained outputs stay in ignored run directories unless explicitly committed.
