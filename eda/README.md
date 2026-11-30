# Exploratory data analysis

Both analyses use the shared Amazon Beauty 2014 5-core data and the prepared
last-two split. Results are retrospective descriptive analyses.

| Analysis | Main report | Code and outputs |
|---|---|---|
| Hrithik | [Captioned findings PDF](hrithik/eda_findings.pdf), [findings](hrithik/findings.md) | [Code](hrithik/eda_beauty_used.py), [verified statistics](hrithik/output/eda_summary_verified.json), [five figure groups](hrithik/output/figures/) |
| Vanshik | [Findings](vanshik/REPORT.md), [executed notebook](vanshik/eda_report.ipynb), [HTML](vanshik/eda_report.html), [figure PDF](vanshik/eda_figures.pdf) | [Code](vanshik/analyze.py), [statistics](vanshik/statistics.json), [seven figures](vanshik/figures/), [tables](vanshik/tables/) |

Download the HTML to open the self-contained document in a browser. Each
subfolder README contains commands using its current location. Source data
remain in the shared `data/` directory.

Vanshik's files originate from branch `vanshik-eda`, commit
`b16937021bf5f498915967ebaee398aa0a82a303`. His original artifact manifest is
retained alongside a new manifest for the relocated files. Hrithik's artifacts
come from the supplied EDA code executed on the repository's raw archive.

Definitions differ across some summaries. Hrithik's rating-transition figure
uses adjacent full-corpus review events, including equal timestamps. Vanshik's
strict-time transition table uses training events with a positive time gap.
Use each figure's stated population, denominator and split when comparing them.
Both analyses document day-level timestamps and the boundary-tie limitation.
