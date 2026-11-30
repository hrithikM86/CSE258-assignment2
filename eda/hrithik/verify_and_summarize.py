import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('eda',root/'eda_beauty_used.py')
eda=importlib.util.module_from_spec(spec);spec.loader.exec_module(eda)
data=Path(__file__).resolve().parents[2] / 'data'
reviews=data/'raw/reviews_Beauty_5.json.gz'
manifest=json.loads((data/'processed/beauty_5core/manifest.json').read_text())
assert hashlib.sha256(reviews.read_bytes()).hexdigest()==manifest['source_sha256']
for name in ['train.csv','validation.csv','test.csv','item_ids.csv']:
    file=data/'processed/beauty_5core'/name
    assert hashlib.sha256(file.read_bytes()).hexdigest()==manifest['output_sha256'][name]
df=eda.make_split(eda.load_reviews(str(reviews)))
meta=eda.load_meta(str(data/'raw/meta_Beauty.json.gz'),set(df.item))
S,A=eda.analyse(df,meta)
user_map={u:i+1 for i,u in enumerate(sorted(df.user.unique()))}
item_map={a:i+1 for i,a in enumerate(sorted(df.item.unique()))}
for saved,partition in [('train','train'),('validation','val'),('test','test')]:
    expected=df[df.split==partition]
    actual=pd.read_csv(data/f'processed/beauty_5core/{saved}.csv')
    assert np.array_equal(expected.user.map(user_map).to_numpy(),actual.user_id.to_numpy())
    assert np.array_equal(expected.item.map(item_map).to_numpy(),actual.item_id.to_numpy())
    assert np.array_equal(expected.ts.to_numpy(),actual.timestamp.to_numpy())
    assert np.array_equal(expected.rating.to_numpy(),actual.rating.to_numpy())
train=df[df.split=='train'];lengths=train.groupby('user').size()
S['timestamp_midnight_utc_share']=float((df.ts%86400==0).mean())
S['training_input_histories_over_50_count']=int(((lengths-1)>50).sum())
S['training_input_histories_over_50_share']=float(((lengths-1)>50).mean())
S['training_next_item_positions_before_window_cap']=int((lengths-1).sum())
S['training_next_item_positions_after_window_cap']=int(np.minimum(lengths-1,50).sum())
S['training_next_item_positions_removed_by_window']=int(np.maximum(lengths-1-50,0).sum())
S['validation_histories_over_50_count']=int((lengths>50).sum())
S['test_histories_over_50_count']=int(((lengths+1)>50).sum())
S['zero_gap_count']=int((A['d2'].gap_days==0).sum())
S['transition_count']=int(len(A['d2']))
S['exact_duplicate_rows_in_audit_columns']=int(df.duplicated(['user','item','rating','ts','review_words','helpful_yes','helpful_total']).sum())
S['repeated_user_item_pairs']=int(df.duplicated(['user','item']).sum())
S['invalid_required_fields']=int((df.user.isna() | df.item.isna() | ~df.rating.isin([1,2,3,4,5]) | (df.ts<=0)).sum())
S['input_reviews_sha256']=hashlib.sha256(reviews.read_bytes()).hexdigest()
S['input_metadata_sha256']=hashlib.sha256((data/'raw/meta_Beauty.json.gz').read_bytes()).hexdigest()
S['split_verification']='All training, validation and test rows match prepared CSVs in user, item, timestamp, rating and order.'
(root/'output/eda_summary_verified.json').write_text(json.dumps(S,indent=2)+'\n')
# Regenerate the supplied five figure groups with the corrected word-count label.
eda.plot_all(S,A,meta,str(root/'output'))
print(json.dumps({k:S[k] for k in ['timestamp_midnight_utc_share','training_input_histories_over_50_count','training_input_histories_over_50_share','training_next_item_positions_before_window_cap','training_next_item_positions_after_window_cap','training_next_item_positions_removed_by_window','validation_histories_over_50_count','test_histories_over_50_count','zero_gap_count','transition_count','split_verification']},indent=2))
