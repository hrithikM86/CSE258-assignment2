"""Check data integrity, aggregate reconciliation, and complete export artifacts."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import nbformat
from PIL import Image
from pypdf import PdfReader
from eda.vanshik.analyze import sha

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'eda/vanshik'

def verify():
    s=json.loads((OUT/'statistics.json').read_text()); checks=[]
    for name,expected in s['inputs_sha256'].items():
        assert sha(ROOT/name)==expected,name
    checks.append('All source hashes remain unchanged, including raw metadata/reviews and frozen embeddings')
    users=pd.read_csv(OUT/'tables/user_summary.csv'); items=pd.read_csv(OUT/'tables/item_summary.csv')
    assert len(users)==s['users'] and len(items)==s['items']
    assert users.train_length.sum()==s['split_rows']['train'] and users.full_length.sum()==s['reviews']
    assert items.train_reviews.sum()==s['split_rows']['train']
    assert len(users[users.tie_group==0])==s['no_boundary_ties']
    ratings=pd.read_csv(OUT/'tables/rating_counts.csv',index_col=0); months=pd.read_csv(OUT/'tables/monthly_split_counts.csv',index_col=0)
    for split,n in s['split_rows'].items():
        assert ratings[split].sum()==n and months[split].sum()==n
    shares=pd.read_csv(OUT/'tables/popularity_shares.csv',index_col=0)
    assert np.allclose(shares.sum().to_numpy(),100)
    retained=pd.read_csv(OUT/'tables/context_retention.csv')
    assert (retained.diff().iloc[1:]>=0).all().all()
    assert s['raw_split_replay_verified'] and all(n==0 for n in s['required_raw_missing'].values())
    checks.append('User/item/rating/monthly totals, percentages, context retention, and tie cohorts reconcile')
    figures=json.loads((OUT/'figure_manifest.json').read_text()); assert len(figures)==7
    for figure in figures:
        with Image.open(OUT/figure['png']) as im:
            assert im.size==(3520,1980),im.size
        assert len(PdfReader(OUT/figure['pdf']).pages)==1
        assert '<svg' in (OUT/figure['svg']).read_text()
    assert len(PdfReader(OUT/'eda_figures.pdf').pages)==7
    checks.append('All seven 3520x1980 PNGs, seven vector PDFs/SVGs, and the combined seven-page PDF exist')
    notebook=nbformat.read(OUT/'eda_report.ipynb',as_version=4)
    code=[c for c in notebook.cells if c.cell_type=='code']
    assert all(c.execution_count is not None for c in code)
    assert all(o.output_type!='error' for c in code for o in c.outputs)
    html=(OUT/'eda_report.html').read_text()
    assert html.lstrip().lower().startswith('<!doctype html>') and html.count('data:image/png;base64,')>=7
    checks.append('Notebook is executed without errors; HTML is standalone with all seven figures embedded')
    references=json.loads((OUT/'reference_checklist.json').read_text()); assert len(references['supplied_images'])==10
    checks.append('All ten supplied lecture images recorded and mapped to the report coverage checklist')
    result={'status':'passed','checks':checks,'input_files_verified':len(s['inputs_sha256']),'figures':7,'executed_code_cells':len(code)}
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': verify()
