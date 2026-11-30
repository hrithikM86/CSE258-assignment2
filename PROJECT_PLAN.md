# Project plan

## Current implementation

The active SASRec family is consolidated in `gsasrec_suite/`. The suite compares one-negative BCE, 32-negative BCE, gBCE, text features, rating features, and fixed/curriculum/confidence semantic sampling with a common backbone and training budget. Older SASRec-family packages have been retired from main and remain in Git history.

| Responsibility | Owner |
|---|---|
| SASRec reference and semantic sampling rules | Vanshik |
| gSASRec, product text and historical rating features | Hrithik |
| Item-based CF and BPR lecture benchmarks | Vanshik |
| FPMC and feature-aware factorization machine | Hrithik |

Shared data preparation, full-catalog Recall@10/NDCG@10, and frozen validation selection support the comparison. Lecture benchmarks use utilities in `shared/`; the suite is self-contained.

## Completed seed-42 experiments

All suite variants and lecture benchmarks have validation and test results. The corrected text-plus-rating model has the highest recorded test Recall@10 of 0.083933 and NDCG@10 of 0.045469. Text alone has the highest feature-model validation NDCG@10. Full scores, subgroup results, limitations and reproduction commands are in [README.md](README.md).

## Remaining work

1. Repeat fixed settings across additional shared seeds on one device and summarize variability.
2. Analyze performance by training product frequency and timestamp-boundary subgroup.
3. Report parameter counts, training cost, and differences between feature and sampling variants.
4. Prepare the final workbook and presentation with the complete development/test-inspection history and single-seed limitations.

[Lecture slides](slides/) and [suite experiment guide](gsasrec_suite/README.md) provide the method references and exact settings.

## Completed dataset EDA

On `vanshik-eda`, seven coordinated figures, a written report, an executed
notebook, offline HTML, vector exports, and aggregate CSVs now cover dataset
EDA and feature/split justification. All ten supplied lecture screenshots were
reviewed and mapped to a coverage checklist. Raw split replay, frozen text masks,
checksums, tie cohorts, and plot totals were verified; no model or source data
was modified. This is retrospective EDA with explicit leakage and chronology
caveats, not new model tuning or causal inference. See [the report](eda/REPORT.md).
Full model-level frequency analysis and multi-seed statistical confirmation
remain separate work from these dataset-level plots.
