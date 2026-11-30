# Amazon Beauty 2014 5-core — measured EDA findings

## Verification
- 198,502 reviews, 22,363 users and 12,101 products.
- All twelve provided count checks pass. Every reconstructed train/validation/test row matches the prepared CSVs in IDs, timestamp, rating and order.
- Both uploaded ZIPs are identical. Raw review bytes and split CSVs match the repository manifest.

## Main findings
1. Histories are short. Median 6, mean 8.88, p90 14, p99 43, maximum 204. Exactly five reviews: 32.03% of users.
2. The data are sparse. Observed matrix density is 0.0734% (sparsity 99.9266%). The top 10% of products receive 42.77% of reviews; product-frequency Gini is 0.499.
3. Dates span 2002-06-12 to 2014-07-23. The 2014 endpoint is partial. Most events (88.31%) are in 2012–2014. Early-year mean ratings have very small sample sizes.
4. Ratings are positive-skewed: mean 4.190, standard deviation 1.167; five stars account for 57.70% and one star for 5.30%.
5. Historical ratings have descriptive association: adjacent-rating Pearson r=0.205; P(next=5 | previous=5)=0.673, compared with 0.442 after a rating <=2. This does not establish causal or predictive gains.
6. Text coverage is high: 12,094 products have a title or description; only 7 lack both. Those text-bearing products account for 99.934% of events. Nonblank descriptions have median 50 words and p90 171.
7. Every Unix timestamp is a UTC midnight: effective resolution is days. Ties cross at least one split boundary for 14,360 users (64.21%). No-boundary-tie users: 8,003.
8. Median adjacent-review gap is 4 days. Equal-timestamp adjacent pairs: 77,402/176,139 (43.94%).
9. Only 127 users (0.57%) have training input sequences longer than 50. If each training sequence is used once, a 50-position window removes 3,382/131,413 potential next-item positions (2.57%). This is not the realized epoch count under user resampling.
10. The global top 10/100/1000 training-popular products contain 1.12%/5.47%/25.66% of test targets. These coverage values are not observed-item-filtered recommendation metrics.

## Notes
The PDF contains the five supplied figure groups (14 panels), captions and interpretations. A 128-word annotation was clarified because whitespace words do not establish tokenizer truncation. No model training was rerun. Descriptive statistics span all events unless explicitly labeled training-only. Figures and machine-readable values are included in the bundle.
