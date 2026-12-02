# Two-speaker recording script

31 main slides · target 20:00 · Vanshik 10:00 / Hrithik 10:00. Appendix slides 32–35 are not timed. Timings are rehearsal targets, not a guarantee of speech speed. Read naturally, pause to point at visuals, and rehearse once before recording.

## Slide 01 · What will they review next?

**Vanshik | 00:00–00:37 | 37 seconds**

Imagine a user who has reviewed a cleanser and a moisturizer. Which product should we put near the top of their next recommendation list? Our project studies that question using Amazon Beauty reviews. We built a shared evaluation pipeline, implemented course baselines and a controlled SASRec family, and tested two ways of extending the model. Our contribution is the comparison itself: separating what helped, what did not, and what the data allows us to conclude.

## Slide 02 · Four questions. One shared benchmark.

**Vanshik | 00:37–01:14 | 37 seconds**

We organized the project around four research questions. First, does training against more random negatives help? Second, at the same budget, what changes when we use generalized binary cross entropy? Third, can product descriptions and historical ratings improve the representation? Fourth, can fixed or adaptive semantic sampling improve the negatives? A common dataset and ranking protocol connect these questions. Our aim is to understand these changes, rather than simply collect a large number of unrelated models.

## Slide 03 · A ranked list, not a star prediction

**Vanshik | 01:14–01:55 | 41 seconds**

For each user, the input is the product history available at prediction time. The output is a score for every product in the catalog. We evaluate where the next reviewed product appears in that ranking. We treat all observed reviews as implicit interactions, regardless of the star rating. That makes this different from rating prediction: we are not trying to guess five stars. Reviews also do not expose every purchase or every product the user saw, so unobserved products are not verified dislikes.

## Slide 04 · A broad catalog. Thin personal histories.

**Vanshik | 01:55–02:35 | 40 seconds**

We use the 2014 Amazon Beauty five-core review subset from the McAuley dataset collection. It contains roughly two hundred thousand reviews, twenty-two thousand users, and twelve thousand products. Five-core means users and products have at least five reviews in the full selected corpus. It does not imply five training observations after holdout. This is a filtered observational benchmark, so conclusions do not automatically generalize to new users or the entire Amazon marketplace. Our local timestamps span June 2002 through July 2014.

## Slide 05 · The typical user gives us four training reviews

**Vanshik | 02:35–03:14 | 39 seconds**

The history distribution matters more than the overall dataset size. The median user has only four training reviews, and ninety percent have at most twelve. A few users contribute much longer histories. Our fifty-step context retains about ninety-seven point four percent of available training prediction positions. That supports a compact sequential model as a sensible hypothesis, while also making simple collaborative filtering a serious baseline. We are describing this retrospectively; the original context setting came from the SASRec setup.

## Slide 06 · Popularity is useful—and insufficient

**Vanshik | 03:14–03:53 | 39 seconds**

Product support is uneven. The most frequent twenty percent of products receive about sixty percent of training reviews. The training matrix is also extremely sparse. This motivates a popularity sanity check and personalized collaborative models. Notice the zero-frequency row in the catalog audit: thirty-three catalog products have no training positives after the split. We retain their held-out targets instead of quietly removing the difficult cases. The held-out columns are descriptive audits, not information used to fit the popularity counts.

## Slide 07 · Feedback and semantics are available context

**Vanshik | 03:53–04:33 | 40 seconds**

Two additional signals motivated feature ablations. Ratings are skewed toward five stars, but users differ in their historical rating style. We therefore tested historical star embeddings rather than using the hidden target rating. Catalog text is almost universal: the frozen MiniLM vectors cover ninety-nine point nine four percent of products. That makes side information feasible even for products with sparse interaction evidence. Coverage is not the same as quality, and metadata timestamps are unavailable, so historical metadata availability remains a limitation.

## Slide 08 · 64.2% of users have a tied holdout boundary

**Vanshik | 04:33–05:16 | 43 seconds**

The most consequential data caveat is temporal resolution. Every stored timestamp falls at UTC midnight, and many reviews share a timestamp. Around sixty-four percent of users have a tie across at least one holdout boundary. Stable raw-file order makes our split reproducible, but it cannot recover true within-day chronology. We therefore report both all users and the eight-thousand-user group without boundary ties. These groups also differ in history lengths, so the no-tie subset is a sensitivity analysis, not a randomized control. Hrithik will explain the models next.

## Slide 09 · The split matches the next-review question

**Hrithik | 05:16–05:53 | 37 seconds**

For each user, we reserve the final review for test and the penultimate review for validation. Earlier reviews form the training history. At test time, the validation interaction becomes part of the observed history. This is a standard next-review benchmark, but it is not a strict global-time deployment simulation because dates overlap across users. BPR is a special case: its learned user factors remain training-only, while the validation item is added to filtering. We do not retrain it on the test query.

## Slide 10 · A research thread we can actually test

**Hrithik | 05:53–06:30 | 37 seconds**

SASRec introduced a causal self-attention approach to sequential recommendation. gSASRec revisits how negative sampling affects confidence and ranking, using more negatives and generalized binary cross entropy. We borrowed that research thread and added product semantics and historical feedback. Our semantic sampler is a course-project extension, not a proven novel method: hard and adaptive negative sampling already have substantial literature. The question we can answer is narrower: under our shared Beauty setup, do these representations and sampling rules improve the recorded ranking metrics?

## Slide 11 · Course models are serious controls

**Hrithik | 06:30–07:07 | 37 seconds**

We also implemented models grounded in the course. Popularity asks whether personalization adds value at all. Item-based collaborative filtering aggregates similarity to observed products. BPR learns user and item factors by ranking positive interactions over sampled unobserved ones. FPMC adds recent-item transitions to personalized preferences. The factorization machine captures pairwise interactions among IDs and side features. These baselines span simple global signals, collaborative structure, sequential behavior, and feature interactions. That makes the neural comparisons much more informative than comparing only related attention models.

## Slide 12 · One backbone. Controlled changes.

**Hrithik | 07:07–07:47 | 40 seconds**

Our active sequential experiments use one corrected SASRec backbone. Product IDs and learned positions feed two causal attention blocks. The final state scores candidate products using the same learned item table as the input. We keep fifty hidden dimensions, length fifty, one attention head, and the same optimizer settings across the suite. Text and ratings are added only to history inputs. Earlier experiments used a different adapted backbone; we consolidated and reran them. Several settings changed together, so the rerun does not identify one isolated cause of improvement.

## Slide 13 · Code walkthrough: prevent future attention

**Hrithik | 07:47–08:23 | 36 seconds**

This excerpt is taken directly from the workbook source. The lower-triangular mask allows a position to attend only to itself and earlier positions. The key mask excludes padding. We apply those masks before the softmax, then combine the weighted values with the reference residual path. This matters because training predicts next items at many positions in parallel: an unmasked model could look ahead and exploit the answer. The full implementation and its initialization and normalization choices remain inspectable in the workbook.

## Slide 14 · gBCE changes the positive term

**Hrithik | 08:23–08:59 | 36 seconds**

The objective contrasts a true next item with sampled negatives. Standard BCE uses the positive and negative logistic terms. Our gBCE implementation multiplies the positive term by beta, determined by the negative budget and calibration setting. Setting t to zero restores BCE. We compare one-negative BCE, thirty-two-negative BCE, and thirty-two-negative gBCE. The implementation sums candidate terms and averages valid sequence positions. Changing the negative count therefore also changes the aggregate loss scale; we explicitly acknowledge that when interpreting the budget comparison.

## Slide 15 · Code walkthrough: the loss matches the claim

**Hrithik | 08:59–09:38 | 39 seconds**

Read the three final lines with the equation from the previous slide. Positive logits receive beta times softplus of the negative score. Negative logits receive ordinary softplus and are summed across candidates. Finally, we average over valid positions. This is the actual corrected-suite implementation in the supplied workbook. It is important to say which reduction is used because the earlier trainer divided by candidate count. Under user-specific exclusions and nonuniform semantic mixtures, the original uniform-sampling calibration guarantee does not directly apply. Vanshik will explain the sampling extension.

## Slide 16 · Change the input—or change the negatives

**Vanshik | 09:38–10:18 | 40 seconds**

Our extensions act in two distinct places. The representation extension adds a learned projection of frozen product text to the history item embedding, and optionally adds an embedding of the observed star rating. The sampling extension leaves that representation unchanged and alters the products contrasted during training. Keeping those ideas separate makes the ablations interpretable. Text vectors are reused from the shared dataset rather than regenerated, padding and missing-text masks remain explicit, and the target review’s rating never enters its prediction input.

## Slide 17 · Harder negatives are a hypothesis

**Vanshik | 10:18–10:59 | 41 seconds**

The semantic pool contains each training target’s top one hundred text neighbors. Fixed sampling replaces half the uniform slots immediately. Curriculum starts with three uniform-only epochs, then gradually reaches the same fifty-percent allocation. Confidence adaptation changes the number per target using the positive score’s margin over the strongest uniform negative. All three retain uniform coverage, filter the same training-observed products, and fall back when no eligible pool exists. Semantically similar items may be plausible future interests, so harder negatives can also be false negatives.

## Slide 18 · Adapt the negatives. Reuse the forward pass.

**Vanshik | 10:59–11:38 | 39 seconds**

This is the actual confidence branch from the workbook. We detach the current states, score the positive and the already drawn uniform negatives, and apply a sigmoid to the margin against the strongest negative. That produces a relative confidence signal, not a calibrated interaction probability. We clamp and scale it to determine how many slots to replace. The selector itself receives no gradient. The final selected candidates still receive normal training gradients, and no second sequence-encoder forward pass is needed.

## Slide 19 · Explainable alternatives earn their place

**Vanshik | 11:38–12:19 | 41 seconds**

For the lecture models, we can connect the equations directly to their behavior. Item-CF sums product similarities across the observed history; validation selected Jaccard. BPR uses a user–item dot product plus item bias and optimizes positive-over-negative score margins. Its selected configuration has sixty-four factors. FPMC additionally models the most recent product, while the factorization machine learns feature interactions. These are meaningful independent alternatives: they make different assumptions about history, generalization, and side information. We do not expect architecture complexity alone to determine the winner.

## Slide 20 · Ranking quality has two meanings

**Vanshik | 12:19–12:59 | 40 seconds**

Recall tells us whether the target enters the top ten. NDCG additionally rewards placing it closer to the top. With one relevant target per user, Recall at ten is also the hit rate. A target at rank one contributes one to NDCG, whereas a target at rank ten contributes about zero point two eight nine. This explains why one method can improve recall while slightly worsening NDCG. We predeclare NDCG as the primary selection metric, and report recall as the complementary measure.

## Slide 21 · Code walkthrough: rank the full catalog fairly

**Vanshik | 12:59–13:40 | 41 seconds**

The evaluator scores the full catalog rather than a small sampled candidate set. This excerpt masks products already present in the user’s available history, retrieves the target score, and counts higher scores. Exact ties are resolved by ascending product ID. Filtering uses the entire observed history even if the encoder truncates its input. All fifty-one validation and one hundred thirty-eight test targets unseen in training remain included. These details are shared across the benchmark, so differences cannot be explained by quietly changing candidate eligibility.

## Slide 22 · The experimental contract

**Vanshik | 13:40–14:22 | 42 seconds**

We made the experiment auditable through a common split and evaluator, a shared sequential backbone, matched optimizer settings, and initialization fingerprints. Checkpoints are selected by validation NDCG before their final test evaluation. However, the complete development history includes earlier test inspection that motivated the corrected suite. We should not describe the whole research process as a pristine untouched-test study. The experiments also use one seed and different model-family tuning histories. Those limitations constrain inference without making the descriptive comparison meaningless. Hrithik will now take us through the results.

## Slide 23 · The full comparison changes the story

**Hrithik | 14:22–15:00 | 38 seconds**

This is the complete comparison, grouped by model family. The feature-enhanced sequential models lead the recorded test metrics. Item-CF remains a strong inexpensive baseline, and the plain one-negative SASRec control does not dominate it. The strongest semantic sampler is confidence adaptation, but it still trails uniform gSASRec. We deliberately show all the relevant alternatives, including negative results, rather than displaying only our favorite extension. Every bar represents one recorded seed; these are not uncertainty estimates. Next we separate the effects behind the overall ranking.

## Slide 24 · More negatives. A subtler loss tradeoff.

**Hrithik | 15:00–15:36 | 36 seconds**

Increasing the uniform negative budget from one to thirty-two coincides with a large improvement: test NDCG rises from roughly zero point zero two five to zero point zero four two five. But the candidate-sum objective also changes scale, so this comparison does not isolate negative count alone. At thirty-two negatives, gBCE improves recall over ordinary BCE but slightly lowers test NDCG. That is a metric tradeoff, not evidence that gBCE wins universally. The controls let us make these narrower, better-supported statements.

## Slide 25 · Features help. Validation still selects.

**Hrithik | 15:36–16:14 | 38 seconds**

Text plus historical ratings produces the highest recorded all-user test recall and NDCG. Relative to uniform gSASRec, the gains are about five point six percent and seven point four percent. We can present that as the best observed test result. However, text alone had the higher validation NDCG. A validation-only choice between those feature variants would select text alone. We do not retrospectively choose the rating variant because it happened to win on test. That distinction protects the interpretation of an otherwise compelling feature result.

## Slide 26 · Semantic sampling falls short.

**Hrithik | 16:14–16:53 | 39 seconds**

All semantic variants finish below uniform gSASRec on the primary all-user test metric. Confidence adaptation is the strongest of the three, but its NDCG is still roughly seven point six percent below uniform. Plausible explanations include false negatives, a mismatch between text similarity and next-review relevance, unsuitable allocation settings, or an objective that was derived for a different sampling distribution. We did not run interventions that isolate those mechanisms, so they remain hypotheses. The negative result is informative because the data, backbone, budget and evaluation are controlled.

## Slide 27 · A second population checks the conclusion

**Hrithik | 16:53–17:29 | 36 seconds**

The secondary report restricts evaluation to users without ties at either holdout boundary. Text plus ratings still has the highest recorded test NDCG, while semantic sampling continues to trail uniform gSASRec. That consistency is useful. The exact ordering of other models changes, and the cohort differs in training-history length, so the performance drop cannot be attributed solely to timestamp uncertainty. We report this as a sensitivity view of the same benchmark, with the original all-user primary metric retained throughout.

## Slide 28 · What our comparison can—and cannot—claim

**Hrithik | 17:29–18:06 | 37 seconds**

Our study is grounded in prior methods, but its numbers are not directly comparable with their headline results. The original SASRec evaluation ranks a target with sampled negatives, whereas we score the full catalog; the dataset counts also differ. The gSASRec paper studies other datasets and training configurations. Our contribution is a transparent adaptation and comparison on the shared Beauty setup. We also avoid claiming calibrated probabilities for our semantic mixtures, because their sampling distribution does not satisfy the original uniform theoretical assumptions.

## Slide 29 · What we built is inspectable

**Hrithik | 18:06–18:43 | 37 seconds**

A substantial part of the work is making the experiment inspectable. We verified the raw-order split and frozen side-information mapping, retained explicit missing-text behavior, implemented independent course models, and consolidated the sequential family into a common suite. Configurations, epoch logs, selection records, and reload results document how the tables were produced. The workbook contains the complete source, and the code excerpts here come from that supplied HTML. Large suite checkpoints remain local. None of this replaces replication, but it makes our evidence traceable.

## Slide 30 · The strongest next experiment is replication

**Hrithik | 18:43–19:21 | 38 seconds**

Before making robust superiority claims, we would repeat fixed configurations across shared seeds and quantify uncertainty. We would also analyze performance by training product frequency and investigate whether improvements serve rare products. For semantic sampling, a useful next study would separate candidate difficulty from the loss correction and test false-negative mitigation explicitly. Historical metadata timing and review-selection bias remain dataset limitations. We intentionally do not report those planned analyses as completed. The existing results are descriptive evidence with a clear path to stronger confirmation.

## Slide 31 · Better evidence. Clearer conclusions.

**Hrithik | 19:21–20:00 | 39 seconds**

Our final takeaway is that richer input context and a larger negative budget were useful in this recorded setting, while semantic sampling did not improve the primary metric. Simple collaborative filtering also earned its place as a serious baseline. We think the strength of the project is the combination of course methods, controlled extensions, careful data auditing, and a transparent negative result. The workbook provides the detailed evidence behind those conclusions. Thank you; the appendix contains the full scores, settings, and references for closer inspection.

