# Hrithik EDA

Start with [eda_findings.pdf](eda_findings.pdf) for all five figure groups
(14 panels), captions and interpretations, or [findings.md](findings.md) for
the concise findings. Individual PDF/PNG plots are in [output/figures/](output/figures/).
The verified numerical summary is [output/eda_summary_verified.json](output/eda_summary_verified.json).

## Reproduce from the repository root

Use your existing activated project environment with NumPy, pandas and Matplotlib.
Restore the shared dataset under `data/` using the root README. Then run:

```sh
python -m eda.hrithik.eda_beauty_used --reviews data/raw/reviews_Beauty_5.json.gz --meta data/raw/meta_Beauty.json.gz --out eda/hrithik/output
python -m eda.hrithik.verify_and_summarize
python -m eda.hrithik.create_pdf
(cd eda/hrithik && pdflatex -interaction=nonstopmode -halt-on-error eda_findings.tex && pdflatex -interaction=nonstopmode -halt-on-error eda_findings.tex)
```

The last step needs a LaTeX installation. The existing compiled PDF is ready
to read. The verification script matches the raw review and split checksums,
replays the split row for row, and regenerates the figure groups. It resolves
the data directory relative to the repository root.

## Source and interpretation

The supplied original script and notebook are preserved under `original/`.
`eda_beauty_used.py` clarifies one annotation: 128 words is a descriptive
reference, not an empirically measured token-truncation threshold. The main
statistics are calculated by the supplied analysis; supplemental verification
adds timestamp-resolution and exact input-window checks. `provenance.json`
records source-input provenance and the environment used for the completed run.

All 198,502 events are used for descriptive summaries unless a figure explicitly
says training-only. Every observed timestamp is at UTC midnight, so effective
resolution is days. Rating associations are descriptive and do not establish
causal feature gains. Raw top-K popularity coverage differs from filtered
recommendation Recall@K. The full-history length-50 statistic and actual
training-input truncation counts are distinguished in the PDF.

Existing model scores, splits and embeddings are the shared experiment inputs.
The EDA was not rerun during this repository organization. Source hashes for
this relocated package are in `artifact_manifest.json`.
