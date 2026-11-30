# EDA deliverables

Start with [REPORT.md](REPORT.md) for findings and feature/split justification,
[eda_report.ipynb](eda_report.ipynb) for executed analysis, or download and open
[eda_report.html](eda_report.html) for the offline report. This is the EDA section,
not the complete final assignment workbook.

Seven coordinated, multi-panel figures are available in `figures/` as PNG, SVG,
and PDF; [eda_figures.pdf](eda_figures.pdf) combines the slide-ready pages.
All numeric aggregates are in `tables/` and `statistics.json`. The palette uses
cobalt, vermilion, chartreuse, ochre and raspberry on warm paper, with labels
and markers so meaning is not carried by color alone.

Reproduce from the repository root using the existing uv-managed `.venv`:

```sh
uv pip install --python .venv/bin/python -r eda/requirements-lock.txt
.venv/bin/python -m eda.analyze
.venv/bin/python -m eda.figures
.venv/bin/python -m eda.publish
.venv/bin/python -m eda.verify
```

The lock records the tested Mac/Python environment; the unpinned direct
requirements are in `requirements.txt`. No trainer, resplitting, or embedding
encoder is invoked. `publish` installs only a project-local kernel into `.venv`.
The notebook asserts that it runs in that isolated environment. Avenir Next is
used when available, with DejaVu Sans as the portable font/symbol fallback.

All ten supplied lecture images were reviewed; `reference_checklist.json`
records basenames and hashes, and REPORT.md maps their requirements to outputs.
The images themselves are not copied into the repository. This analysis is
explicitly retrospective: training-only summaries, held-out descriptive audits,
and quoted existing model comparisons are labeled separately. No causal or
statistical-significance claim is made. Source-input hashes are checked again
by `verify`; `verification.json` records the outcome.
