"""Reproducible retrospective EDA; never alters source data or fits models."""
from pathlib import Path
import ast, csv, gzip, hashlib, json, re
from collections import defaultdict
import numpy as np
import pandas as pd
from shared.protocol import verify_split

ROOT=Path(__file__).resolve().parents[2]
SPLIT=ROOT/'data/processed/beauty_5core'
OUT=ROOT/'eda/vanshik'

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()

def quantiles(x):
    return {str(p):float(np.percentile(x,p)) for p in (0,25,50,75,90,95,99,100)}

def analyze():
    (OUT/'tables').mkdir(parents=True,exist_ok=True)
    fingerprint=verify_split(SPLIT)
    manifest=json.loads((SPLIT/'manifest.json').read_text())
    data={name:pd.read_csv(SPLIT/f'{name}.csv') for name in ('train','validation','test')}
    all_rows=pd.concat([frame.assign(split=name) for name,frame in data.items()],ignore_index=True)
    users=pd.read_csv(SPLIT/'user_ids.csv'); items=pd.read_csv(SPLIT/'item_ids.csv')
    nusers,nitems=len(users),len(items)
    assert len(all_rows)==manifest['reviews'] and not all_rows.duplicated(['user_id','item_id']).any()
    for name,frame in data.items():
        assert not frame.isna().any().any() and len(frame)==manifest['split_rows'][name]
        assert frame.rating.isin([1,2,3,4,5]).all()
        assert frame.user_id.between(1,nusers).all() and frame.item_id.between(1,nitems).all()
    train=data['train']; count=train.groupby('user_id').size().reindex(range(1,nusers+1))
    pop=train.groupby('item_id').size().reindex(range(1,nitems+1),fill_value=0)
    fullpop=all_rows.groupby('item_id').size().reindex(range(1,nitems+1),fill_value=0)
    h=count.rename('train_length').to_frame(); h['full_length']=h.train_length+2
    groups={u:g for u,g in train.groupby('user_id',sort=True)}
    val=data['validation'].set_index('user_id'); test=data['test'].set_index('user_id')
    h['train_validation_tie']=[int(groups[u].timestamp.iloc[-1]==val.loc[u,'timestamp']) for u in h.index]
    h['validation_test_tie']=(val.timestamp==test.timestamp).astype(int)
    h['tie_group']=h.train_validation_tie+2*h.validation_test_tie
    saved=pd.read_csv(SPLIT/'boundary_ties.csv').set_index('user_id')
    assert h[['train_validation_tie','validation_test_tie']].equals(saved)
    assert (h.full_length>=5).all() and (fullpop>=5).all()
    gaps=[]; transitions=np.zeros((5,5),dtype=int)
    for u,g in groups.items():
        dt=np.diff(g.timestamp.to_numpy()); assert (dt>=0).all(); gaps.extend(dt/86400)
        r=g.rating.to_numpy(dtype=int)
        for a,b in zip(r[:-1][dt>0],r[1:][dt>0]): transitions[a-1,b-1]+=1
    gaps=np.asarray(gaps)
    all_rows['date']=pd.to_datetime(all_rows.timestamp,unit='s',utc=True)
    all_rows['month']=all_rows.date.dt.strftime('%Y-%m')
    monthly=pd.crosstab(all_rows.month,all_rows.split).reindex(columns=['train','validation','test'],fill_value=0)
    monthly=monthly.reindex(pd.period_range(all_rows.month.min(),all_rows.month.max(),freq='M').astype(str),fill_value=0)
    monthly.index.name='month'
    ratings=pd.crosstab(all_rows.rating,all_rows.split).reindex(index=range(1,6),columns=['train','validation','test'],fill_value=0)
    h['mean_rating']=train.groupby('user_id').rating.mean()
    band_edges=[-1,0,4,9,19,49,np.inf]; band_names=['0','1–4','5–9','10–19','20–49','50+']
    catalog=pop.rename('train_reviews').to_frame()
    catalog['band']=pd.cut(catalog.train_reviews,band_edges,labels=band_names)
    title=['']*(nitems+1); desc=['']*(nitems+1); present=set()
    mapping=dict(zip(items.asin,items.item_id)); pattern=re.compile(r"['\"]asin['\"]\s*:\s*['\"]([^'\"]+)")
    def clean(value):
        if isinstance(value,list): value=' '.join(x for x in value if isinstance(x,str))
        return ' '.join(value.split()) if isinstance(value,str) else ''
    with gzip.open(ROOT/'data/raw/meta_Beauty.json.gz','rt',encoding='utf-8') as source:
        for line in source:
            match=pattern.search(line)
            if not match or match.group(1) not in mapping: continue
            try: record=json.loads(line)
            except json.JSONDecodeError: record=ast.literal_eval(line)
            item=mapping[record['asin']]; present.add(item)
            title[item]=title[item] or clean(record.get('title'))
            desc[item]=desc[item] or clean(record.get('description'))
    catalog['title_words']=[len(x.split()) for x in title[1:]]
    catalog['description_words']=[len(x.split()) for x in desc[1:]]
    catalog['text_type']=np.select([(catalog.title_words>0)&(catalog.description_words>0),catalog.title_words>0,catalog.description_words>0],['Title + description','Title only','Description only'],default='No text')
    with np.load(SPLIT/'item_text_embeddings.npz',allow_pickle=False) as source:
        vectors=source['embeddings']; flags=source['has_text']; encoder=str(source['model_name'])
    assert vectors.shape==(nitems+1,384) and np.isfinite(vectors).all()
    expected=np.array([bool(a or b) for a,b in zip(title,desc)])
    assert np.array_equal(flags,expected) and not vectors[~flags].any()
    norms=np.linalg.norm(vectors[flags],axis=1); assert np.allclose(norms,1,atol=1e-4)
    catalog['has_text']=flags[1:]
    shares=pd.DataFrame(index=band_names)
    shares['Catalog']=catalog.band.value_counts(sort=False).reindex(band_names).to_numpy()/nitems*100
    for name,frame in data.items():
        b=catalog.loc[frame.item_id,'band'].value_counts(sort=False).reindex(band_names,fill_value=0)
        shares[name]=b.to_numpy()/len(frame)*100
    lengths=np.array([5,10,20,50,100,200]); positions=np.maximum(count.to_numpy()-1,0)
    retention=pd.DataFrame({'context':lengths,'users_covered_pct':[100*(count<=k).mean() for k in lengths],
        'training_positions_retained_pct':[100*np.minimum(positions,k).sum()/positions.sum() for k in lengths]})
    # Raw-file replay confirms stable timestamp order and last-two split, rather than assuming it.
    user_map=dict(zip(users.reviewer_id,users.user_id)); raw=defaultdict(list); missing=defaultdict(int)
    rawpath=ROOT/'data/raw/reviews_Beauty_5.json.gz'
    assert sha(rawpath)==manifest['source_sha256']
    with gzip.open(rawpath,'rt',encoding='utf-8') as source:
        for number,line in enumerate(source):
            record=json.loads(line)
            for key in ('reviewerID','asin','overall','unixReviewTime'):
                missing[key]+=int(record.get(key) is None)
            raw[user_map[record['reviewerID']]].append((int(record['unixReviewTime']),number,int(mapping[record['asin']]),float(record['overall'])))
    for u,rows in raw.items():
        rows.sort(key=lambda x:(x[0],x[1]))
        observed=list(groups[u][['timestamp','item_id','rating']].itertuples(index=False,name=None))+[(val.loc[u,'timestamp'],val.loc[u,'item_id'],val.loc[u,'rating']),(test.loc[u,'timestamp'],test.loc[u,'item_id'],test.loc[u,'rating'])]
        assert [(t,i,r) for t,_,i,r in rows]==observed
    ordered=np.sort(pop.to_numpy())[::-1]; lorenz=np.r_[0,np.cumsum(np.sort(pop.to_numpy()))/pop.sum()]
    gini=float(1-2*np.trapezoid(lorenz,dx=1/nitems))
    stats={'users':nusers,'items':nitems,'reviews':len(all_rows),'split_rows':{k:len(v) for k,v in data.items()},
        'date_min_utc':str(all_rows.date.min().date()),'date_max_utc':str(all_rows.date.max().date()),
        'train_density_pct':100*len(train)/(nusers*nitems),'full_density_pct':100*len(all_rows)/(nusers*nitems),
        'history_quantiles':quantiles(count),'full_history_quantiles':quantiles(h.full_length),
        'train_popularity_quantiles':quantiles(pop),'popularity_gini':gini,
        'top_catalog_review_share_pct':{str(p):float(100*ordered[:int(np.ceil(nitems*p/100))].sum()/ordered.sum()) for p in (1,5,10,20)},
        'ratings_counts':{name:{str(k):int(v) for k,v in ratings[name].items()} for name in data},
        'train_mean_rating':float(train.rating.mean()),'train_five_star_pct':100*float((train.rating==5).mean()),
        'users_all_five_star_train_pct':100*float((h.mean_rating==5).mean()),
        'metadata_products_matched':len(present),'text_type_counts':{str(k):int(v) for k,v in catalog.text_type.value_counts().items()},
        'text_available_items':int(flags[1:].sum()),'text_missing_items':int((~flags[1:]).sum()),
        'text_available_catalog_pct':100*float(flags[1:].mean()),
        'text_available_interaction_pct':{name:100*float(flags[frame.item_id].mean()) for name,frame in data.items()},
        'cold_items_in_training':int((pop==0).sum()),'cold_items_with_text':int(catalog.loc[pop==0,'has_text'].sum()),
        'cold_targets':{name:int((pop.loc[frame.item_id].to_numpy()==0).sum()) for name,frame in data.items() if name!='train'},
        'tie_group_counts':{str(k):int(v) for k,v in h.tie_group.value_counts().sort_index().items()},
        'boundary_tied_users':int((h.tie_group>0).sum()),'no_boundary_ties':int((h.tie_group==0).sum()),
        'training_adjacent_gaps':len(gaps),'training_same_timestamp_gap_pct':100*float((gaps==0).mean()),
        'stored_midnight_utc_pct':100*float((all_rows.timestamp%86400==0).mean()),
        'required_raw_missing':dict(missing),'repeated_user_item_pairs':int(all_rows.duplicated(['user_id','item_id']).sum()),
        'raw_split_replay_verified':True,'encoder':encoder,'embedding_norm_min':float(norms.min()),'embedding_norm_max':float(norms.max()),
        'manifest_sha256':fingerprint,'inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [*SPLIT.glob('*.csv'),SPLIT/'manifest.json',SPLIT/'item_text_embeddings.npz',rawpath,ROOT/'data/raw/meta_Beauty.json.gz',ROOT/'runs/gsasrec_suite/all_users.csv',ROOT/'runs/gsasrec_suite/without_boundary_ties.csv']},
        'analysis_timing':'Retrospective EDA after existing model runs. Train-derived summaries are distinguished from descriptive held-out audits. No refitting or retuning.'}
    assert stats['boundary_tied_users']==manifest['boundary_ties']['either_boundary']
    assert stats['cold_targets']==manifest['targets_unseen_in_training']
    stats['invariants_checked']=['split checksums','raw review checksum','exact raw-order last-two split replay','IDs and ratings valid','no required missing fields','unique user-item pairs','full 5-core','boundary tie flags','text mask reconstructed from metadata','zero missing/padding vectors','normalized 384-dimensional vectors','cold-target counts']
    h.to_csv(OUT/'tables/user_summary.csv',index_label='user_id'); catalog.to_csv(OUT/'tables/item_summary.csv',index_label='item_id')
    monthly.to_csv(OUT/'tables/monthly_split_counts.csv'); ratings.to_csv(OUT/'tables/rating_counts.csv'); shares.to_csv(OUT/'tables/popularity_shares.csv',index_label='train_frequency')
    retention.to_csv(OUT/'tables/context_retention.csv',index=False)
    pd.DataFrame(transitions,index=range(1,6),columns=range(1,6)).to_csv(OUT/'tables/strict_time_rating_transitions.csv',index_label='previous_rating')
    edges=[-1,0,1,7,30,90,365,np.inf]; labels=['Same timestamp','1 day','2–7 days','8–30 days','31–90 days','91–365 days','>365 days']
    gapcounts=pd.Series(pd.cut(gaps,edges,labels=labels)).value_counts(sort=False)
    gapcounts.rename('count').to_csv(OUT/'tables/training_gap_counts.csv',index_label='gap')
    (OUT/'statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps({k:stats[k] for k in ['users','items','reviews','history_quantiles','text_type_counts','training_same_timestamp_gap_pct','raw_split_replay_verified']},indent=2),flush=True)
    return stats

if __name__=='__main__': analyze()
