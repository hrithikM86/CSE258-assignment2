# Complete corrected-backbone SASRec family

Extract gsasrec_suite/ into recommender beside data/. Activate the existing
.venv with NumPy and PyTorch. This package contains the model and data helpers.
It uses the existing split and frozen item_text_embeddings.npz. No text model
or additional dataset download is needed.

## One-command run

From recommender:

    bash gsasrec_suite/run_all.sh

The command first smoke-checks all eight unique modes using two training
batches each and full validation. It then trains every mode on the full data,
selects checkpoints using validation NDCG@10, freezes their hashes, evaluates
all selected checkpoints on test, and generates the final tables.

The modes are SASRec/1-negative BCE, SASRec/32-negative BCE, gSASRec/32-negative
gBCE, gSASRec+text, gSASRec+text+ratings, fixed semantic mixture, epoch curriculum,
and confidence-adaptive sampling. The uniform-control report row uses the same
gSASRec baseline checkpoint because their settings are identical. Eight runs
produce nine report rows. Independent RNG streams preserve user sampling and
uniform negative draws across the 32-negative modes. Shared backbone initial
weights match across every mode and the report checks their fingerprints.

Common settings: 50 dimensions, max length 50, two blocks, one head, dropout 0.5,
Adam lr=0.001 with betas=(0.9,0.98), batch 128, up to 201 epochs, patience 20,
seed 42, four CPU threads. Each training run starts from fresh initialization.

## Semantic sampling

Vanshik's rule definitions are ported to the corrected shared item table:
- Fixed: 16 uniform and 16 semantic draws per target.
- Curriculum: three uniform-only epochs, then ramp the semantic fraction to
  50 percent over ten epochs, rounding to the nearest number of slots.
- Confidence: three uniform-only epochs, then c=sigmoid(positive score minus
  highest uniform-negative score). Semantic fraction is 0.5*clamp(2*c-1,0,1).
  The selector is detached from gradients and reuses current sequence states.

All modes exclude all user training-observed items from negative pools. This
eligibility differs from the earlier sampling branch, which excluded only the
current positive. Semantic choices come from the target product's top 100 text
neighbors, filtered by the same eligibility rule. Missing text or an empty
eligible neighbor pool falls back to the already drawn uniform candidates.
Sampling uses replacement and an independent NumPy stream. Neighbor ties use
ascending item ID. Requested/actual semantic counts are recorded every epoch.
The original immutable text file is hashed and the cache records provenance.

## Features and loss

Text inputs add a trainable 384-to-50 projection of frozen product vectors.
The rating arm also adds trainable star embeddings. Features are added to the
scaled item embedding before position embeddings and dropout. Padding and
missing text are masked. Training uses only ratings of observed input items;
target ratings stay hidden. Test adds the validation review and its rating.
Candidate scoring always uses the same learned item table as sequence inputs.

Loss sums candidate terms and averages valid positions. This matches the
previous corrected-backbone experiment and original SASRec scale at k=1.
It differs from the older weak gSASRec trainer's division by k+1. gBCE uses
alpha=k/(catalog_size-1) and beta=1-t*(1-alpha), with t=0.5. User-specific negative
exclusion and nonuniform semantic mixtures mean exact calibration guarantees
from the original uniform theory do not apply to this complete setup.

## Outputs

runs/gsasrec_suite/ contains each mode's best.pt, config.json, metrics.jsonl,
validation.json, summary.json, and test_reload.json. The root contains
frozen_selection.json, comparison.md, comparison.json, all_users.csv, and
without_boundary_ties.csv. Reports cover all 22,363 users and the 8,003-user
subset without ties at either split boundary. Full-catalog evaluation filters
observed items, breaks score ties by ascending ID, and retains unseen targets.

Directories must be new to preserve results. For another run or seed:

    bash gsasrec_suite/run_all.sh --output runs/gsasrec_suite_seed43 --seed 43

If interrupted, completed checkpoints remain available. To continue manually,
run unfinished modes with python -m gsasrec_suite.experiment --mode MODE
--output OUTPUT --seed SEED. Existing mode directories are rejected; choose a
fresh output path for an interrupted mode rather than overwriting its files.
The default orchestrator starts a fresh complete suite each time.

To print the report again:

    python -m gsasrec_suite.compare

## Provenance and validation status

model.py is copied from the project's SASRec PyTorch port. Its upstream reference
is github.com/kang205/SASRec commit e3738967fddab206d6eeb4fda433e7a7034dd8b1.
LICENSE-SASRec.txt preserves attribution. Semantic neighbor construction is
copied from gsasrec_adaptive/neighbors.py. The semantic rules follow Vanshik's
fixed, curriculum and confidence designs with the eligibility adaptation above.
The gSASRec paper is https://arxiv.org/abs/2308.07192.

Python syntax, shell syntax and archive integrity were checked. No model code,
smoke experiments or training were executed in the cloud. The one-command
runner executes smoke experiments locally before all full runs. Previously
observed test results motivated this analysis; document that sequence when
presenting the new results, which remain exploratory until replicated.
