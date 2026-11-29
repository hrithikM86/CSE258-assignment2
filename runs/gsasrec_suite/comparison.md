# Corrected-backbone comparison

Seed 42. Uniform-control row reuses the baseline checkpoint.

## All users

| Model | Epoch | Val Recall@10 | Val NDCG@10 | Test Recall@10 | Test NDCG@10 |
|---|---:|---:|---:|---:|---:|
| SASRec (1 negative, BCE) | 66 | 0.068282 | 0.035276 | 0.050753 | 0.025249 |
| SASRec (32 negatives, BCE) | 66 | 0.099674 | 0.055917 | 0.076734 | 0.042522 |
| gSASRec | 64 | 0.104548 | 0.058471 | 0.079506 | 0.042350 |
| gSASRec + text | 99 | 0.108304 | 0.060914 | 0.082592 | 0.044447 |
| gSASRec + text + ratings | 93 | 0.106560 | 0.060827 | 0.083933 | 0.045469 |
| gSASRec uniform control (same baseline run) | 64 | 0.104548 | 0.058471 | 0.079506 | 0.042350 |
| gSASRec + fixed semantic mixture | 79 | 0.067835 | 0.038766 | 0.056477 | 0.032502 |
| gSASRec + curriculum sampling | 53 | 0.069132 | 0.038738 | 0.056656 | 0.032438 |
| gSASRec + confidence-adaptive sampling | 66 | 0.085096 | 0.049357 | 0.068193 | 0.039130 |

## Without boundary ties

| Model | Epoch | Val Recall@10 | Val NDCG@10 | Test Recall@10 | Test NDCG@10 |
|---|---:|---:|---:|---:|---:|
| SASRec (1 negative, BCE) | 66 | 0.044358 | 0.022776 | 0.036236 | 0.017392 |
| SASRec (32 negatives, BCE) | 66 | 0.070474 | 0.036832 | 0.056479 | 0.031104 |
| gSASRec | 64 | 0.076471 | 0.040180 | 0.058603 | 0.030527 |
| gSASRec + text | 99 | 0.077846 | 0.041640 | 0.058478 | 0.029895 |
| gSASRec + text + ratings | 93 | 0.076346 | 0.040991 | 0.063476 | 0.032733 |
| gSASRec uniform control (same baseline run) | 64 | 0.076471 | 0.040180 | 0.058603 | 0.030527 |
| gSASRec + fixed semantic mixture | 79 | 0.054230 | 0.028880 | 0.048107 | 0.025158 |
| gSASRec + curriculum sampling | 53 | 0.056354 | 0.028144 | 0.044733 | 0.022561 |
| gSASRec + confidence-adaptive sampling | 66 | 0.060727 | 0.032676 | 0.049356 | 0.025663 |
