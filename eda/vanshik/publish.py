"""Build an executed, self-contained EDA notebook/HTML and a source-backed report."""
from pathlib import Path
import hashlib,json,os,subprocess,sys
import pandas as pd
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'eda/vanshik'

def publish():
    s=json.loads((OUT/'statistics.json').read_text()); figures=json.loads((OUT/'figure_manifest.json').read_text())
    retention=pd.read_csv(OUT/'tables/context_retention.csv').set_index('context').loc[50]
    sections=[
    ('User histories','01_user_histories',f'''The training history median is **{s['history_quantiles']['50']:.0f} reviews**, the 90th percentile is {s['history_quantiles']['90']:.0f}, and the maximum is {s['history_quantiles']['100']:.0f}. A 50-step context covers {retention.users_covered_pct:.2f}% of validation users in full and retains {retention.training_positions_retained_pct:.2f}% of available training next-item positions. Thus compact sequence models and CF/BPR controls are reasonable hypotheses for this sparse setting. The 50-step choice originally came from the SASRec setup; this retrospective distribution is consistent with it, not evidence that EDA originally selected it. Longer histories still exist; the CCDF includes the complete tail.'''),
    ('Product popularity','02_product_popularity',f'''Only **{s['train_density_pct']:.4f}%** of possible training user–product pairs are observed. The most frequent 20% of catalog products account for **{s['top_catalog_review_share_pct']['20']:.2f}%** of training interactions; training-frequency Gini is {s['popularity_gini']:.3f}. This supports a popularity sanity check, personalized CF/BPR comparisons, and head/tail reporting. Frequency bands are defined on training only; held-out target shares are descriptive audits. Full-corpus 5-core filtering does not guarantee training coverage after splitting: **{s['cold_items_in_training']} products have no training positives**, while {s['cold_targets']['validation']} validation and {s['cold_targets']['test']} test targets concern such items. They remain in evaluation. No power-law fit, debiasing effect, or exposure propensity is inferred.'''),
    ('Ratings and historical feedback','03_ratings',f'''Training ratings average **{s['train_mean_rating']:.3f} stars**; **{s['train_five_star_pct']:.2f}%** are five-star. Yet the task predicts the next *reviewed* item, not its star rating or whether the user liked it. **{s['users_all_five_star_train_pct']:.2f}%** of users give only five-star ratings within training, while other users have different styles. This motivates testing historical star embeddings and available-history rating proportions. The transition heatmap uses training pairs on strictly increasing dates only; repeated-timestamp pairs are excluded because order is ambiguous. Target ratings and target review text are never permissible input features. Transition associations do not establish next-item predictiveness.'''),
    ('Text availability and metadata','04_text_availability',f'''The raw metadata reconstruction matches the frozen embedding mask exactly. **{s['text_type_counts'].get('Title + description',0):,} products have title and description**, {s['text_type_counts'].get('Title only',0):,} have title only, and {s['text_missing_items']} have neither. The existing normalized **384-dimensional MiniLM** vectors cover **{s['text_available_catalog_pct']:.4f}%** of catalog products, including **all {s['cold_items_with_text']} training-unseen products**. This makes text projection and semantic-neighbor hypotheses feasible without generating embeddings. Missing/padding rows are zero and masks are preserved. Short titles and varied description lengths show that coverage is not uniform information quality. Metadata lacks version/publication timestamps, so historical availability at each review date cannot be proved. Semantically similar unobserved products are not verified dislikes; false negatives remain a plausible concern, not a measured cause of sampling failure.'''),
    ('Timestamp ties and uncertainty','05_timestamp_ties',f'''**{s['boundary_tied_users']:,}/{s['users']:,} users ({s['boundary_tied_users']/s['users']*100:.2f}%)** have a tie at one or both holdout boundaries; **{s['no_boundary_ties']:,}** have neither. **{s['training_same_timestamp_gap_pct']:.2f}%** of adjacent training reviews have equal timestamps. All recorded epoch timestamps occur at UTC midnight: the stored data supports date-level resolution, not intraday purchase order. Stable raw-file order is a reproducible tie-break, not ground-truth chronology. Dropping all tied users would materially change the cohort; the no-tie analysis is therefore a sensitivity report alongside the predeclared all-user metric. Its different history-length distribution means it is not a randomized control. Boundary-tie uncertainty is distinct from within-training ties.'''),
    ('Calendar coverage and split policy','06_calendar_and_split',f'''The local review subset spans **{s['date_min_utc']} to {s['date_max_utc']} UTC**. Monthly volume and split composition are shown separately because early years have far fewer records. The saved policy assigns each user’s last review to test and penultimate to validation, retaining {s['split_rows']['train']:,} training, {s['split_rows']['validation']:,} validation, and {s['split_rows']['test']:,} test events. The audit replayed the entire split from original raw timestamps and raw-file order and obtained an exact match. Validation queries use training history; test queries add validation. BPR user factors remain training-only and validation enters filtering. Dates overlap across users and across splits, so this is a next-review benchmark—not a strict global-calendar deployment simulation. No split was changed after examining outcomes.'''),
    ('Feature justification and existing ablations','07_feature_justification','''Sparse histories motivate compact ID/sequence models and credible CF/BPR baselines; uneven product support motivates popularity and frequency analysis; broad catalog text coverage permits frozen text features; historical rating variation motivates numerical-feedback context. The final panel quotes the existing corrected-suite seed-42 test results without refitting: text plus ratings leads recorded all-user test metrics, but text alone had the higher feature-model validation NDCG. Text-only NDCG declines on the no-boundary-tie subset, so its benefit is population-dependent. Semantic sampling underperforms uniform gSASRec; EDA feasibility does not prove an effective sampler. The plotted changes are descriptive model comparisons, not confidence intervals, causal effects, or significance tests. These EDA plots were prepared after those runs and must not be presented as preregistered feature selection.''')]
    report=f'''# Amazon Beauty: EDA and feature justification

**Retrospective dataset audit and presentation figures.** Branch `vanshik-eda`; no model retraining, data resplitting, or embedding generation. All ten supplied lecture screenshots were reviewed. This report addresses basic dataset properties, meaningful phenomena, missing/noisy information, feature hypotheses, and split validity; it does not replace the full modeling/literature/results sections of the assignment.

## Dataset and provenance

The project uses Amazon Beauty **2014 5-core**: **{s['reviews']:,} reviews, {s['users']:,} users, {s['items']:,} products**. Reviews are observational feedback, not a complete purchase or exposure log. The [dataset provider](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) describes reviews and catalog metadata and lists the Beauty 5-core subset as 198,502 records. Our actual subset dates are measured locally, not copied from the date range of the complete Amazon collection. The 5-core selection excludes many low-activity users/products and limits generalization beyond this benchmark.

The raw review checksum, six prepared CSV checksums, exact stable-order split replay, ID/rating ranges, unique user–item pairs, 5-core property, boundary flags, metadata coverage, and frozen vector masks/norms were verified. Required raw fields have zero missing values and the prepared rows have zero repeated user–item pairs. This does not certify absence of bots, selection bias, or semantic noise. Full checks and hashes are in `statistics.json`.

**Scope:** training distributions support feature discussion; held-out plots are labeled descriptive audits. Existing test results were already known. No figures or subgroup findings were used to refit or retune models.

'''
    for title,name,body in sections:
        report+=f'## {title}\n\n![{title}](figures/{name}.png)\n\n{body}\n\n'
    report+='''## Feature and leakage checklist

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
'''
    (OUT/'REPORT.md').write_text(report)
    summary=pd.DataFrame({'Quantity':['Reviews','Users','Products','Train reviews','Validation targets','Test targets','Median train history','Train density (%)','Boundary-tied users','Text-bearing products'],'Value':[s['reviews'],s['users'],s['items'],s['split_rows']['train'],s['split_rows']['validation'],s['split_rows']['test'],s['history_quantiles']['50'],s['train_density_pct'],s['boundary_tied_users'],s['text_available_items']]})
    summary.to_csv(OUT/'tables/dataset_overview.csv',index=False)
    nb=nbformat.v4.new_notebook(); cells=[nbformat.v4.new_markdown_cell(report.split('## User histories')[0]),nbformat.v4.new_code_cell("from pathlib import Path\nimport json, sys\nimport pandas as pd\nfrom IPython.display import display, Image\nROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'eda/vanshik/statistics.json').exists())\nassert (ROOT / 'eda/vanshik/statistics.json').exists()\nassert Path(sys.prefix).resolve() == (ROOT / '.venv').resolve(), 'Use the isolated project environment'\nS = json.loads((ROOT / 'eda/vanshik/statistics.json').read_text())\ndisplay(pd.read_csv(ROOT / 'eda/vanshik/tables/dataset_overview.csv'))\nprint('Audit checks:', ', '.join(S['invariants_checked']))")]
    for title,name,body in sections:
        cells += [nbformat.v4.new_markdown_cell('## '+title+'\n\n'+body),nbformat.v4.new_code_cell(f"display(Image(filename=str(ROOT / 'eda/vanshik/figures/{name}.png'), width=1400))")]
    cells += [nbformat.v4.new_markdown_cell('## Feature and leakage checklist'+report.split('## Feature and leakage checklist')[1]),nbformat.v4.new_code_cell("display(pd.read_csv(ROOT / 'eda/vanshik/tables/context_retention.csv'))\ndisplay(pd.read_csv(ROOT / 'eda/vanshik/tables/popularity_shares.csv'))\nprint('Source audit: eda/vanshik/analyze.py; figure definitions: eda/vanshik/figures.py. No models were rerun.')")]
    nb.cells=cells; nb.metadata.kernelspec={'display_name':'Beauty EDA (.venv)','language':'python','name':'beauty-eda'}
    subprocess.run([sys.executable,'-m','ipykernel','install','--prefix',str(ROOT/'.venv'),'--name','beauty-eda','--display-name','Beauty EDA (.venv)'],check=True,capture_output=True)
    os.environ['JUPYTER_PATH']=str(ROOT/'.venv/share/jupyter')
    client=NotebookClient(nb,timeout=120,kernel_name='beauty-eda',resources={'metadata':{'path':str(ROOT)}})
    client.execute(); nbformat.write(nb,OUT/'eda_report.ipynb')
    html,_=HTMLExporter(template_name='lab').from_notebook_node(nb)
    css='<style>body{background:#FBFAF6}.jp-Notebook{max-width:1600px;margin:auto}.jp-RenderedHTMLCommon h1,.jp-RenderedHTMLCommon h2{color:#17212B}.jp-RenderedHTMLCommon a{color:#2347D8}.jp-RenderedImage img{max-width:100%;height:auto}</style>'
    html=html.replace('</head>',css+'</head>'); (OUT/'eda_report.html').write_text('\n'.join(line.rstrip() for line in html.splitlines())+'\n')
    print('Saved REPORT.md, executed notebook, and standalone HTML.',flush=True)

if __name__=='__main__': publish()
