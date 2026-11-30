import json
from pathlib import Path
root=Path(__file__).resolve().parent
S=json.loads((root/'output/eda_summary_verified.json').read_text())
def pct(x,d=1):return f'{100*x:.{d}f}\\%'
head=r'''\documentclass[11pt,a4paper,landscape]{article}
\usepackage[margin=0.65in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,microtype,graphicx,booktabs,tabularx,xcolor,fancyhdr,enumitem}
\usepackage[colorlinks=true,urlcolor=blue!55!black,linkcolor=blue!55!black]{hyperref}
\definecolor{navy}{HTML}{1F3A5F}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small\textcolor{navy}{Amazon Beauty 2014 5-core · Exploratory Data Analysis}}\fancyhead[R]{\small Full-data descriptive analysis}\fancyfoot[C]{\thepage}
\setlength{\headheight}{15pt}
\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}
\renewcommand{\arraystretch}{1.18}
\setlist[itemize]{leftmargin=*,itemsep=5pt,topsep=5pt}
\hypersetup{pdftitle={Amazon Beauty EDA: Plots and Findings},pdfauthor={CSE 258 Project}}
\newcommand{\plotpage}[4]{\clearpage{\Large\bfseries\color{navy}#1}\par\vspace{3mm}\begin{center}\includegraphics[width=0.97\linewidth,height=3.65in,keepaspectratio]{#2}\end{center}\vspace{-3mm}{\small\textbf{Caption.} #3}\par\vspace{2mm}#4}
\begin{document}
{\Huge\bfseries\color{navy}Amazon Beauty: EDA plots and findings}\par
{\large Measured from the repository's raw review and product-metadata files using the supplied EDA code.}\par\vspace{3mm}
\begin{minipage}[t]{0.43\linewidth}
\textbf{Verified data snapshot}\par
\begin{tabularx}{\linewidth}{Xr}\toprule
Users & 22,363\\
Products & 12,101\\
Reviews & 198,502\\
Train / validation / test & 153,776 / 22,363 / 22,363\\
Date range & 2002-06-12 to 2014-07-23\\
Observed matrix density & 0.0734\%\\
Products with title or description & 12,094 (99.94\%)\\
Users without boundary ties & 8,003 (35.8\%)\\\bottomrule
\end{tabularx}
\vspace{3mm}
\textbf{Integrity.} Raw reviews match the saved manifest checksum. Reconstructed training, validation and test rows match the existing prepared CSVs in user ID, item ID, timestamp, rating, and order. All twelve supplied count checks pass.
\end{minipage}\hfill
\begin{minipage}[t]{0.53\linewidth}
\textbf{Principal findings}
\begin{itemize}
\item Histories are short: median 6 reviews; 32.0\% of users have exactly 5. A full history exceeds 50 items for 153 users (0.68\%).
\item Popularity is concentrated: the top 10\% of products receive 42.8\% of all reviews; item Gini is 0.499.
\item Ratings are positive-skewed: mean 4.19 stars; 57.7\% are five-star reviews.
\item Historical ratings are associated: adjacent-rating Pearson $r=0.205$. This association does not establish a causal or model-performance benefit.
\item Every timestamp is at UTC midnight. The stored Unix seconds provide day-level resolution; 64.2\% of users have a tie at a split boundary.
\item Text coverage is nearly complete. Only 7 products lack both title and description, but exact encoder-token truncation remains unmeasured.
\end{itemize}
\end{minipage}
\vfill
{\small Scope: all 198,502 review events for descriptive statistics unless a caption explicitly says training-only. This document contains the five figure groups produced by the supplied script, comprising 14 panels.}
'''
pages=[]
pages.append(r'''\plotpage{E1 · User activity and product frequency}{output/figures/E1_activity.pdf}{Panel (a) shows full user-history lengths with log-scaled user counts. Values beyond the 99.5th-percentile display cap are pooled, and the red line marks a length-50 context reference. Panel (b) shows product review frequencies over all events, with logarithmic bins and axes. Solid and dashed guides mark medians and 90th percentiles.}{
\textbf{Findings.} User histories have median 6, mean 8.88, 90th percentile 14 and maximum 204 reviews. Products have median 9, 90th percentile 34 and maximum 431 reviews. These measured short histories help motivate compact sequential models; they do not prove which model will generalize best.

\textbf{Window diagnostic.} Full histories exceed 50 for 0.68\% of users. Actual training inputs are one item shorter than the training history: 127 users (0.57\%) exceed the length-50 training-input window. Counting each user's training sequence once, a window cap retains 128,031 of 131,413 possible next-item positions (2.57\% omitted). The suite samples users with replacement, so this is a structural count, not its realized per-epoch target count.
}''')
pages.append(r'''\plotpage{E2 · Rating distribution and temporal coverage}{output/figures/E2_ratings_time.pdf}{Panel (a) reports the fraction of reviews at each star value. Panel (b) counts reviews by calendar month. Panel (c) shows annual mean rating as a line and annual review volume as gray bars on a separate right axis. The coverage ends on 23 July 2014, so 2014 is incomplete.}{
\textbf{Findings.} Reviews span 12 June 2002--23 July 2014. The mean rating is 4.190 with sample standard deviation 1.167. Five-star reviews account for 57.70\%, four-star reviews for 20.02\%, and one-star reviews for 5.30\%. Overall, 88.31\% of events occur in 2012--2014.

\textbf{Interpretation.} Feedback is strongly positive-skewed. Early annual means are based on very few observations (4 reviews in 2002 and 9 in 2003), so their fluctuations should not be interpreted as stable temporal effects. Calendar-month totals across years also mix unequal exposure periods and changing activity; these plots alone do not establish seasonality.
}''')
pages.append(r'''\plotpage{E3 · Catalog text and split-boundary ambiguity}{output/figures/E3_text_ties.pdf}{Panel (a) counts title/description availability among reviewed products. Panel (b) shows nonblank description lengths, pooled above 600 words for display; the dashed line is a 128-word reference, not a measured encoder-token limit. Panel (c) counts users with train--validation ties, validation--test ties, both, either, or neither. These categories overlap.}{
\textbf{Findings.} Metadata covers all 12,101 products. Titles are nonblank for 12,094 products and descriptions for 11,163. The 12,094 products with either field account for 99.934\% of review events. Among nonblank descriptions, median length is 50 words and the 90th percentile is 171. Description length exceeds 128 words for 14.42\% of all products.

\textbf{Temporal implication.} All timestamps are exact UTC midnights. A stable raw-file tie-break makes sequences reproducible but does not recover within-day order. There are 10,662 train--validation ties, 9,719 validation--test ties, and 6,021 users with both. The union is 14,360 users (64.21\%); the 8,003-user no-boundary-tie subgroup remains a useful sensitivity analysis. It may still contain internal training ties.
}''')
pages.append(r'''\plotpage{E4 · Historical rating dynamics}{output/figures/E4_rating_dynamics.pdf}{Panel (a) is a row-normalized transition matrix for adjacent ratings within the stable user ordering. Panel (b) averages item-level mean ratings within ten popularity groups; tied product frequencies are broken deterministically. Panel (c) averages user-level mean ratings within activity groups. Both latter panels use unweighted group means of item/user means. Panels (b) and (c) use truncated vertical axes.}{
\textbf{Findings.} Adjacent ratings have Pearson correlation 0.205. The next rating is five stars after 67.27\% of five-star reviews, compared with 44.20\% after a review of two stars or below. Meanwhile, 12.62\% of users assign five stars to every review. Mean item ratings across popularity deciles range from about 4.157 to 4.217 without a monotonic pattern.

\textbf{Interpretation.} Historical feedback contains descriptive structure that can motivate rating-aware inputs. This analysis spans all events and may reflect stable user generosity, product mix, or ties as well as sequence effects. It does not demonstrate that historical ratings cause better next-item ranking, and no statistical-significance test is implied.
}''')
pages.append(r'''\plotpage{E5 · Popularity concentration and sequence gaps}{output/figures/E5_popularity_sequence.pdf}{Panel (a) accumulates all reviews over products sorted from most to least reviewed; the diagonal is an equal-frequency reference. Panel (b) measures test-target membership in the globally top-K products ranked by training frequency. This is raw coverage before user-specific observed-product filtering, so it is not Recall@K. Panel (c) shows logarithmic inter-review day gaps; zero gaps are placed at 1/24 day for display.}{
\textbf{Findings.} The top 1\%, 10\%, and 20\% of products account for 10.48\%, 42.77\%, and 58.10\% of reviews. The 10 / 100 / 1,000 most popular training products cover 1.12\% / 5.47\% / 25.66\% of test targets. Median inter-review gap is 4 days; the 90th percentile is 208 days. Of 176,139 adjacent review pairs, 77,402 (43.94\%) share a timestamp and 46.64\% are at most one day apart.

\textbf{Sequence diagnostic.} The last-training-item to validation-target pair appears elsewhere in training for 11.23\% of users. No validation target repeats a product in that user's training history. These facts provide context for transition models and candidate filtering, with within-day ordering still uncertain.
}''')
end=r'''\clearpage
{\Large\bfseries\color{navy}Methods, verification, and limits}\par\vspace{3mm}
\begin{minipage}[t]{0.49\linewidth}
\textbf{What was executed}
\begin{itemize}
\item The two uploaded ZIPs are byte-identical. The supplied \texttt{eda\_beauty.py} was executed on the actual Beauty review and metadata downloads already archived in the project repository.
\item Both compressed inputs passed gzip integrity checks. The review checksum and prepared split checksums match the manifest. Every reconstructed split row matches the prepared CSVs in content and order.
\item The analysis reproduces the stable timestamp sort and last-two holdout. ASIN/user mappings use the same deterministic ordering.
\item All five supplied figure groups are included. One annotation was clarified: 128 whitespace words is a reference point, not a verified 256-token truncation threshold. No source statistic was replaced to make a check pass.
\item Supplemental checks measure UTC-midnight timestamps, actual input-window truncation, and exact agreement with the existing split. No model training was performed.
\end{itemize}
\end{minipage}\hfill
\begin{minipage}[t]{0.47\linewidth}
\textbf{How to use the findings}
\begin{itemize}
\item Descriptive analysis uses all review events. Fitting features or selecting models should continue to use training/validation information according to the established protocol.
\item There are 33 products with no training interactions, yielding 51 validation and 138 test target events on training-unseen products. The script also counts 52 test targets absent from the union of all training and validation products; this alternative diagnostic does not replace the training-only count.
\item The 1.92\% of full-history events outside each user's latest 50 events is an abstract full-history statistic. It is not the actual training-position loss; the latter is the separately calculated 2.57\% structural count on page 2.
\item Description word counts do not measure tokenizer truncation. Review timestamps do not give within-day event order. The plots do not establish exposure, actual purchases, causal feature benefits, or significance.
\item Prefer the numerical summary and these captions over automatically generated prose when integrating the EDA into the paper and notebook.
\end{itemize}
\end{minipage}
\vfill
{\small Data source: \url{https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html}. \par Repository archive snapshot: \texttt{dc0708b9e5eb69fd3a1d8debb20172975b47face}. Machine-readable findings and reproducible scripts accompany this PDF.}
\end{document}
'''
(root/'eda_findings.tex').write_text(head+'\n'.join(pages)+end)
findings=f'''# Amazon Beauty 2014 5-core — measured EDA findings

## Verification
- {S['reviews']:,} reviews, {S['users']:,} users and {S['items']:,} products.
- All twelve provided count checks pass. Every reconstructed train/validation/test row matches the prepared CSVs in IDs, timestamp, rating and order.
- Both uploaded ZIPs are identical. Raw review bytes and split CSVs match the repository manifest.

## Main findings
1. Histories are short. Median {S['history_len']['median']:g}, mean {S['history_len']['mean']:.2f}, p90 {S['history_len']['p90']:g}, p99 {S['history_len']['p99']:g}, maximum {S['history_len']['max']}. Exactly five reviews: {100*S['frac_users_with_exactly_5']:.2f}% of users.
2. The data are sparse. Observed matrix density is {100*S['density']:.4f}% (sparsity {100*S['sparsity']:.4f}%). The top 10% of products receive {100*S['share_top10pct_items']:.2f}% of reviews; product-frequency Gini is {S['gini_items']:.3f}.
3. Dates span {S['date_min']} to {S['date_max']}. The 2014 endpoint is partial. Most events (88.31%) are in 2012–2014. Early-year mean ratings have very small sample sizes.
4. Ratings are positive-skewed: mean {S['rating_mean']:.3f}, standard deviation {S['rating_std']:.3f}; five stars account for {100*S['star_share']['5']:.2f}% and one star for {100*S['star_share']['1']:.2f}%.
5. Historical ratings have descriptive association: adjacent-rating Pearson r={S['corr_prev_next_rating']:.3f}; P(next=5 | previous=5)={S['p_next5_given_prev5']:.3f}, compared with {S['p_next5_given_prev_le2']:.3f} after a rating <=2. This does not establish causal or predictive gains.
6. Text coverage is high: {S['items_with_text']:,} products have a title or description; only {S['items_without_text']} lack both. Those text-bearing products account for {100*S['frac_events_with_text_item']:.3f}% of events. Nonblank descriptions have median {S['desc_words']['median']:g} words and p90 {S['desc_words']['p90']:g}.
7. Every Unix timestamp is a UTC midnight: effective resolution is days. Ties cross at least one split boundary for {S['ties']['either']:,} users ({100*S['ties']['either']/S['users']:.2f}%). No-boundary-tie users: {S['ties']['none']:,}.
8. Median adjacent-review gap is {S['gap_days']['median']:g} days. Equal-timestamp adjacent pairs: {S['zero_gap_count']:,}/{S['transition_count']:,} ({100*S['gap_days']['frac_zero']:.2f}%).
9. Only {S['training_input_histories_over_50_count']} users ({100*S['training_input_histories_over_50_share']:.2f}%) have training input sequences longer than 50. If each training sequence is used once, a 50-position window removes {S['training_next_item_positions_removed_by_window']:,}/{S['training_next_item_positions_before_window_cap']:,} potential next-item positions (2.57%). This is not the realized epoch count under user resampling.
10. The global top 10/100/1000 training-popular products contain {100*S['test_target_in_top10_pop']:.2f}%/{100*S['test_target_in_top100_pop']:.2f}%/{100*S['test_target_in_top1000_pop']:.2f}% of test targets. These coverage values are not observed-item-filtered recommendation metrics.

## Notes
The PDF contains the five supplied figure groups (14 panels), captions and interpretations. A 128-word annotation was clarified because whitespace words do not establish tokenizer truncation. No model training was rerun. Descriptive statistics span all events unless explicitly labeled training-only. Figures and machine-readable values are included in the bundle.
'''
(root/'findings.md').write_text(findings)
