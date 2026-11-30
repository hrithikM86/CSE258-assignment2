"""Editorial, slide-ready scientific figures from auditable aggregate tables."""
from pathlib import Path
import json,textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap,LogNorm
from matplotlib.ticker import PercentFormatter,NullFormatter
from matplotlib.backends.backend_pdf import PdfPages

OUT=Path(__file__).resolve().parent
INK='#17212B'; PAPER='#FBFAF6'; COBALT='#2347D8'; FLAME='#EF4823'; GOLD='#D49A00'; LIME='#9DAF00'; ROSE='#C2185B'; GRAY='#6B7078'
SPLITS={'train':COBALT,'validation':GOLD,'test':FLAME}
CMAP=LinearSegmentedColormap.from_list('cobalt_paper',['#F3F2E9','#A7B5F1',COBALT,'#101C65'])
RATING=[ROSE,FLAME,GOLD,LIME,COBALT]
FONT=Path('/System/Library/Fonts/Avenir Next.ttc')
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT)); font=font_manager.FontProperties(fname=str(FONT)).get_name()
else: font='DejaVu Sans'
plt.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':11,'figure.facecolor':PAPER,'axes.facecolor':PAPER,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#B9B9AF','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':13,'axes.labelsize':11,'axes.axisbelow':True,'grid.color':'#DADAD1','grid.alpha':.65,'savefig.facecolor':PAPER,'svg.fonttype':'none','pdf.fonttype':42})
FIGURES=[]

def canvas(number,title,subtitle,footer):
    fig=plt.figure(figsize=(16,9)); fig.text(.06,.94,f'{number:02d}',color=FLAME,size=18,weight='bold')
    fig.text(.105,.94,title,size=25,weight='bold',va='baseline')
    fig.text(.06,.882,subtitle,size=12,color=GRAY)
    fig.text(.06,.035,'\n'.join(textwrap.wrap(footer,160)),size=10,color=GRAY,va='bottom')
    return fig

def panel(ax,title,xlabel=None,ylabel=None):
    ax.set_title(title,loc='left',pad=14)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    ax.grid(axis='y',linewidth=.6)

def save(fig,name):
    folder=OUT/'figures'; folder.mkdir(exist_ok=True)
    for fmt in ('png','pdf','svg'):
        path=folder/f'{name}.{fmt}'; fig.savefig(path,dpi=220)
        if fmt=='svg': path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    FIGURES.append((name,fig)); print('Saved',name,flush=True)

def histories(s,u):
    fig=canvas(1,'Many users, very short personal histories','TRAIN ONLY • Every user retains at least three reviews after the two holdouts.',
        'Why it matters: compact sequence models and nonsequential CF/BPR are credible baselines. Context retention describes available supervision, not a performance guarantee.')
    gs=fig.add_gridspec(2,2,left=.07,right=.95,top=.79,bottom=.22,wspace=.36,hspace=.65,width_ratios=[1.2,1])
    ax=fig.add_subplot(gs[:,0]); edges=[2,3,4,5,7,10,15,25,50,100,np.inf]; labels=['3','4','5','6–7','8–10','11–15','16–25','26–50','51–100','101+']
    counts=pd.cut(u.train_length,edges,labels=labels).value_counts(sort=False); p=counts.to_numpy()/len(u)*100
    bars=ax.bar(range(len(p)),p,color=[COBALT]*6+[FLAME]*4,width=.76)
    for bar,n in zip(bars,counts): ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.4,f'{int(n):,}',ha='center',size=9)
    ax.set_xticks(range(len(p)),labels,rotation=35,ha='right'); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.set_ylim(0,max(p)*1.2)
    panel(ax,'A  |  Distribution of training history','Reviews available per user','Share of users')
    ax.text(.98,.91,f'Median {u.train_length.median():.0f}\n90th percentile {u.train_length.quantile(.9):.0f}\nMaximum {u.train_length.max():.0f}',transform=ax.transAxes,ha='right',va='top',size=13,weight='bold')
    ax=fig.add_subplot(gs[0,1]); lengths=np.sort(u.train_length.unique()); survival=np.array([(u.train_length>=k).mean()*100 for k in lengths]); ax.step(lengths,survival,where='post',color=FLAME,lw=2.4); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(3,max(lengths)); ax.set_xticks([3,10,50,200],[3,10,50,200]); ax.set_ylim(.003,110)
    panel(ax,'B  |  How many users need a longer context?','Minimum history length','Users with at least this many (%)')
    ax.axvline(50,color=GRAY,ls='--',lw=1); ax.text(52,12,'50-step context',size=10)
    ax=fig.add_subplot(gs[1,1]); r=pd.read_csv(OUT/'tables/context_retention.csv'); x=np.arange(len(r)); ax.plot(x,r.training_positions_retained_pct,'o-',color=COBALT,lw=2,label='Training next-item positions'); ax.plot(x,r.users_covered_pct,'s--',color=FLAME,lw=1.5,label='Users fully covered at validation'); ax.set_xticks(x,r.context); ax.set_ylim(40,102); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.legend(frameon=False,fontsize=9,loc='lower right')
    panel(ax,'C  |  Retention as context grows','Maximum context length','Retained / fully covered')
    save(fig,'01_user_histories')

def popularity(s,it):
    fig=canvas(2,'The catalog is broad; interaction evidence is uneven','TRAIN ONLY • Product frequency is defined without validation or test labels.',
        'Why it matters: retain popularity and CF baselines, assess head/tail behavior, and keep cold targets. A skewed distribution alone does not prove a power law or popularity bias.')
    gs=fig.add_gridspec(2,2,left=.07,right=.95,top=.79,bottom=.22,wspace=.35,hspace=.65,width_ratios=[1.05,1])
    ordered=np.sort(it.train_reviews.to_numpy())[::-1]; positive=ordered[ordered>0]; ax=fig.add_subplot(gs[0,0]); ax.loglog(np.arange(1,len(positive)+1),positive,color=COBALT,lw=2.5)
    panel(ax,'A  |  Rank–frequency profile','Product rank (most frequent first)','Training reviews')
    ax.text(.04,.14,f'{s["cold_items_in_training"]} catalog products\nhave zero training reviews',transform=ax.transAxes,color=FLAME,size=11)
    ax=fig.add_subplot(gs[1,0]); x=np.arange(len(ordered)+1)/len(ordered)*100; y=np.r_[0,np.cumsum(ordered)/ordered.sum()*100]; ax.fill_between(x,y,x,color=GOLD,alpha=.2); ax.plot(x,y,color=FLAME,lw=2.5); ax.plot([0,100],[0,100],color=GRAY,ls='--',lw=1)
    for k in (1,10,20):
        j=int(np.ceil(len(ordered)*k/100)); ax.scatter(x[j],y[j],color=INK,s=25,zorder=4)
        ax.annotate(f'Top {k}% → {y[j]:.1f}%',(x[j],y[j]),xytext=(x[j]+8,y[j]-5),size=9,arrowprops={'arrowstyle':'-','color':GRAY})
    ax.set_xlim(0,100); ax.set_ylim(0,103); panel(ax,'B  |  Concentration, without assuming a power law','Share of catalog, ranked by training frequency (%)','Cumulative training reviews (%)')
    ax=fig.add_subplot(gs[:,1]); shares=pd.read_csv(OUT/'tables/popularity_shares.csv',index_col=0); values=shares.to_numpy(); ax.imshow(values,cmap=CMAP,vmin=0,vmax=max(values.max(),40),aspect='auto')
    ax.set_xticks(range(4),['Catalog\nproducts','Train\nreviews','Validation\ntargets','Test\ntargets']); ax.set_yticks(range(6),shares.index); ax.set_ylabel('Training reviews per product'); ax.set_title('C  |  Catalog mass versus evaluation demand',loc='left',pad=18)
    for i in range(6):
        for j in range(4): ax.text(j,i,f'{values[i,j]:.2f}%',ha='center',va='center',color='white' if values[i,j]>values.max()*.53 else INK,size=12,weight='bold')
    fig.text(.75,.105,'Each column totals 100%.\nHeld-out columns are descriptive audits, not fitting inputs.',ha='center',size=10,color=GRAY)
    save(fig,'02_product_popularity')

def ratings(s,u):
    fig=canvas(3,'Reviewing an item is not the same as liking it','TRAIN-DERIVED FEATURES • Ratings describe past feedback; the next target’s rating is never an input.',
        'Why it matters: model the next reviewed product as implicit feedback; historical star embeddings can add context. Rating patterns motivate an ablation, not a causal or predictive guarantee.')
    gs=fig.add_gridspec(2,2,left=.07,right=.95,top=.79,bottom=.22,wspace=.35,hspace=.65,width_ratios=[1,1.05])
    rc=pd.read_csv(OUT/'tables/rating_counts.csv',index_col=0); ax=fig.add_subplot(gs[0,0]); x=np.arange(5)
    for j,split in enumerate(SPLITS): ax.bar(x+(j-1)*.24,rc[split]/rc[split].sum()*100,.22,label=split.title(),color=SPLITS[split])
    ax.set_xticks(x,['1★','2★','3★','4★','5★']); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.legend(frameon=False,ncol=3,fontsize=9); panel(ax,'A  |  Ratings across the saved splits',None,'Share of interactions')
    ax=fig.add_subplot(gs[1,0]); ax.hist(u.mean_rating,bins=np.linspace(1,5,33),color=ROSE,edgecolor=PAPER); panel(ax,'B  |  Users differ in their rating style','User’s mean training rating','Users'); ax.text(.02,.86,f'{s["users_all_five_star_train_pct"]:.1f}% of users give only 5★\nin their training history',transform=ax.transAxes,size=10)
    ax=fig.add_subplot(gs[:,1]); counts=pd.read_csv(OUT/'tables/strict_time_rating_transitions.csv',index_col=0).to_numpy(); matrix=counts/counts.sum(1,keepdims=True)*100; ax.imshow(matrix,cmap=CMAP,vmin=0,vmax=100,aspect='equal'); ax.set_xticks(range(5),['1★','2★','3★','4★','5★']); ax.set_yticks(range(5),['1★','2★','3★','4★','5★']); ax.set_xlabel('Next observed training rating'); ax.set_ylabel('Previous training rating'); ax.set_title('C  |  Rating transitions with strictly increasing dates',loc='left',pad=18)
    for i in range(5):
        for j in range(5): ax.text(j,i,f'{matrix[i,j]:.1f}%',ha='center',va='center',color='white' if matrix[i,j]>55 else INK,size=11)
    fig.text(.74,.105,f'Rows sum to 100%; n={counts.sum():,} adjacent pairs.\nEqual-timestamp pairs excluded; no validation/test transitions.',ha='center',size=10,color=GRAY)
    save(fig,'03_ratings')

def text_coverage(s,it):
    fig=canvas(4,'Catalog text is nearly universal, but not uniform','FROZEN SIDE INFORMATION • Metadata availability is audited against the existing MiniLM mask.',
        'Why it matters: text can supplement sparse interaction histories. Availability is not quality; metadata has no historical crawl timestamps, and similar text does not certify a negative preference.')
    gs=fig.add_gridspec(2,2,left=.14,right=.95,top=.79,bottom=.22,wspace=.45,hspace=.65,width_ratios=[1.05,1])
    ax=fig.add_subplot(gs[0,0]); names=['Title + description','Title only','Description only','No text']; counts=[s['text_type_counts'].get(n,0) for n in names]; y=np.arange(4)
    ax.barh(y,counts,color=[COBALT,GOLD,ROSE,FLAME]); ax.set_yticks(y,names); ax.invert_yaxis(); ax.set_xlim(0,max(counts)*1.22)
    for row,n in enumerate(counts): ax.text(n+100,row,f'{n:,}',va='center',weight='bold')
    panel(ax,'A  |  What text actually exists?','Catalog products',None)
    ax=fig.add_subplot(gs[1,0]);
    for column,label,color in [('title_words','Title',FLAME),('description_words','Description',COBALT)]:
        values=np.sort(it.loc[it[column]>0,column]); ax.plot(values,np.arange(1,len(values)+1)/len(values)*100,color=color,lw=2.2,label=f'{label} (n={len(values):,})')
    ax.set_xscale('log'); ax.yaxis.set_major_formatter(PercentFormatter(100)); ax.legend(frameon=False,fontsize=9); panel(ax,'B  |  Nonblank text lengths','Whitespace-delimited words (log scale)','Cumulative products')
    ax=fig.add_subplot(gs[:,1]); rows=[]; sizes=[]
    for band in ['0','1–4','5–9','10–19','20–49','50+']:
        g=it[it.band==band]; sizes.append(len(g)); rows.append([100*(g.title_words>0).mean(),100*(g.description_words>0).mean(),100*g.has_text.mean()])
    values=np.array(rows); ax.imshow(values,cmap=CMAP,vmin=0,vmax=100,aspect='auto'); ax.set_xticks(range(3),['Title\npresent','Description\npresent','Embedding\navailable']); ax.set_yticks(range(6),[f'{b}  (n={n:,})' for b,n in zip(['0','1–4','5–9','10–19','20–49','50+'],sizes)]); ax.set_ylabel('Training reviews per product'); ax.set_title('C  |  Coverage across the interaction-frequency spectrum',loc='left',pad=18)
    for i in range(6):
        for j in range(3): ax.text(j,i,f'{values[i,j]:.2f}%',color='white' if values[i,j]>55 else INK,ha='center',va='center',weight='bold')
    fig.text(.76,.105,f'{s["cold_items_with_text"]}/{s["cold_items_in_training"]} training-unseen products have text.\nMissing vectors and padding are verified as zeros.',ha='center',size=10,color=GRAY)
    save(fig,'04_text_availability')

def timestamp_ties(s,u):
    fig=canvas(5,'A reproducible order can still be an uncertain order',f'DATE RESOLUTION • {s["stored_midnight_utc_pct"]:.0f}% of stored timestamps fall at UTC midnight; within-day event order is unavailable.',
        'Why it matters: stable raw-file order makes the split reproducible, not chronologically verified within a day. Report the no-boundary-tie cohort as a sensitivity analysis, not a randomized control.')
    gs=fig.add_gridspec(2,2,left=.09,right=.95,top=.79,bottom=.22,wspace=.43,hspace=.65)
    ax=fig.add_subplot(gs[:,0]); matrix=np.array([[s['tie_group_counts'].get(str(a+2*b),0) for b in (0,1)] for a in (0,1)])
    ax.imshow(matrix,cmap=CMAP,aspect='equal'); ax.set_xticks([0,1],['Distinct dates','Same timestamp']); ax.set_yticks([0,1],['Distinct dates','Same timestamp']); ax.set_xlabel('Validation → test boundary'); ax.set_ylabel('Last train → validation boundary'); ax.set_title('A  |  Joint holdout-boundary ambiguity',loc='left',pad=20)
    for i in (0,1):
        for j in (0,1): ax.text(j,i,f'{matrix[i,j]:,}\n{matrix[i,j]/len(u)*100:.1f}%',ha='center',va='center',size=20,weight='bold',color='white' if matrix[i,j]>matrix.max()*.55 else INK)
    fig.text(.28,.105,f'{s["boundary_tied_users"]:,} users have at least one tied boundary\n{s["no_boundary_ties"]:,} have neither boundary tied',ha='center',size=11,weight='bold')
    ax=fig.add_subplot(gs[0,1]); gaps=pd.read_csv(OUT/'tables/training_gap_counts.csv'); p=gaps['count']/gaps['count'].sum()*100; ax.bar(range(len(gaps)),p,color=[FLAME]+[COBALT]*6); ax.set_xticks(range(len(gaps)),['Same\ntimestamp','1d','2–7d','8–30d','31–90d','91–365d','>365d']); ax.yaxis.set_major_formatter(PercentFormatter(100)); panel(ax,'B  |  Spacing between adjacent training reviews',None,'Share of training pairs')
    ax=fig.add_subplot(gs[1,1]); labels=['Neither','Train/val\nonly','Val/test\nonly','Both']; data=[u.loc[u.tie_group==k,'train_length'].to_numpy() for k in range(4)]
    boxes=ax.boxplot(data,tick_labels=labels,patch_artist=True,showfliers=False,medianprops={'color':INK,'linewidth':1.8})
    for box,color in zip(boxes['boxes'],[LIME,GOLD,ROSE,FLAME]): box.set_facecolor(color); box.set_alpha(.75)
    ax.set_yscale('log'); ax.set_yticks([3,5,10,20,50],[3,5,10,20,50]); ax.yaxis.set_minor_formatter(NullFormatter()); panel(ax,'C  |  Tie cohorts also differ in history length',None,'Training reviews (log scale)')
    fig.text(.75,.105,'Boxes: Q1–Q3; line: median; whiskers: 1.5×IQR; fliers omitted.',ha='center',size=9,color=GRAY)
    save(fig,'05_timestamp_ties')

def calendar_split(s,u):
    fig=canvas(6,'A per-user holdout preserves the next-review task','SPLIT AUDIT • The saved split was replayed exactly from timestamp plus raw-file order.',
        'Why it matters: leave-two-out matches the next-review benchmark. Calendar overlap across users means this is not a strict global-time deployment simulation; test diagnostics are retrospective.')
    gs=fig.add_gridspec(2,2,left=.07,right=.95,top=.79,bottom=.22,wspace=.35,hspace=.65,height_ratios=[1.1,1])
    monthly=pd.read_csv(OUT/'tables/monthly_split_counts.csv',index_col=0); dates=pd.to_datetime(monthly.index+'-01')
    ax=fig.add_subplot(gs[0,:]); ax.stackplot(dates,*[monthly[k].to_numpy() for k in SPLITS],labels=['Train','Validation','Test'],colors=list(SPLITS.values()),alpha=.92); ax.legend(ncol=3,frameon=False,loc='upper left'); panel(ax,'A  |  Monthly review volume across the actual saved splits',None,'Reviews per calendar month')
    ax.text(.98,.9,f'{s["date_min_utc"]} to {s["date_max_utc"]}',transform=ax.transAxes,ha='right',weight='bold')
    ax=fig.add_subplot(gs[1,0]); fractions=monthly.div(monthly.sum(axis=1).replace(0,np.nan),axis=0).to_numpy().T*100; ax.imshow(fractions,aspect='auto',cmap=CMAP,vmin=0,vmax=100,interpolation='nearest'); ax.set_yticks(range(3),['Train','Validation','Test']); ticks=np.linspace(0,len(monthly)-1,7).astype(int); ax.set_xticks(ticks,monthly.index[ticks],rotation=30,ha='right'); ax.set_xlabel('Calendar month'); ax.set_title('B  |  Split composition within each calendar month',loc='left',pad=15)
    ax=fig.add_subplot(gs[1,1]); ax.axis('off'); ax.set_title('C  |  What is available at prediction time?',loc='left',pad=15)
    blocks=[(.02,.62,.53,'Earlier reviews',COBALT),(.60,.62,.16,'Val',GOLD),(.80,.62,.16,'Test',FLAME)]
    for x,y,w,label,color in blocks:
        ax.add_patch(plt.Rectangle((x,y),w,.20,color=color,transform=ax.transAxes)); ax.text(x+w/2,y+.10,label,ha='center',va='center',color='white',weight='bold',transform=ax.transAxes)
    ax.text(.02,.43,'Validation query  =  training history',transform=ax.transAxes,size=12)
    ax.text(.02,.27,'Test query  =  training history + validation',transform=ax.transAxes,size=12)
    ax.text(.02,.07,'Select settings on validation; keep target ratings hidden.\nBPR factors remain training-only; validation enters filtering.',transform=ax.transAxes,size=10,color=GRAY)
    save(fig,'06_calendar_and_split')

def feature_evidence(s):
    fig=canvas(7,'Data patterns motivate features; ablations test their value','RETROSPECTIVE CONNECTION • Existing seed-42 results are quoted from the corrected suite, not rerun or retuned.',
        'Interpretation: EDA motivates hypotheses, not causal claims. Text + ratings leads recorded all-user test scores, but text alone wins feature-model validation; all results are single-seed and exploratory.')
    gs=fig.add_gridspec(1,2,left=.06,right=.95,top=.79,bottom=.22,wspace=.4,width_ratios=[1,1.05])
    ax=fig.add_subplot(gs[0,0]); ax.axis('off'); rows=[('Sparse personal history',f'Median {s["history_quantiles"]["50"]:.0f} training reviews','Compact sequence model; CF/BPR controls'),('Broad text coverage',f'{s["text_available_catalog_pct"]:.2f}% of catalog has frozen text','Projected title/description vectors; zero fallback'),('Unequal rating styles',f'{s["train_five_star_pct"]:.1f}% of training reviews are 5★','Historical ratings only; never the target rating'),('Ambiguous split boundaries',f'{s["boundary_tied_users"]/s["users"]*100:.1f}% of users have a boundary tie','Stable ordering + no-tie sensitivity report')]
    for i,(label,evidence,decision) in enumerate(rows):
        y=.96-i*.24; color=[COBALT,FLAME,ROSE,GOLD][i]; ax.add_patch(plt.Rectangle((0,y-.18),.012,.18,color=color,transform=ax.transAxes)); ax.text(.04,y,label,weight='bold',size=13,va='top',transform=ax.transAxes); ax.text(.04,y-.065,evidence,size=11,transform=ax.transAxes,va='top'); ax.text(.04,y-.12,'\n'.join(textwrap.wrap(decision,49)),size=10,color=GRAY,transform=ax.transAxes,va='top')
    ax=fig.add_subplot(gs[0,1]); allusers=pd.read_csv(OUT.parent/'runs/gsasrec_suite/all_users.csv').set_index('model'); no_ties=pd.read_csv(OUT.parent/'runs/gsasrec_suite/without_boundary_ties.csv').set_index('model'); base='gSASRec'; names=['gSASRec + text','gSASRec + text + ratings','gSASRec + fixed semantic mixture','gSASRec + curriculum sampling','gSASRec + confidence-adaptive sampling']; labels=['+ text','+ text + ratings','+ fixed semantic','+ curriculum','+ confidence']; y=np.arange(5)
    delta_a=np.array([allusers.loc[n,'test_ndcg_at_10']-allusers.loc[base,'test_ndcg_at_10'] for n in names]); delta_b=np.array([no_ties.loc[n,'test_ndcg_at_10']-no_ties.loc[base,'test_ndcg_at_10'] for n in names])
    for row,a,b in zip(y,delta_a,delta_b): ax.plot([a,b],[row,row],color='#B9B9AF',lw=2,zorder=1)
    ax.scatter(delta_a,y,s=90,color=COBALT,label='All users',zorder=3); ax.scatter(delta_b,y,s=70,color=FLAME,marker='D',label='No boundary ties',zorder=3); ax.axvline(0,color=INK,lw=1); ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlabel('Change in test NDCG@10 versus uniform gSASRec'); ax.set_title('Recorded feature/sampling comparisons',loc='left',pad=16); fig.legend(*ax.get_legend_handles_labels(),frameon=False,loc='lower right',bbox_to_anchor=(.95,.09),ncol=2,fontsize=10); ax.grid(axis='x'); ax.set_xlim(min(delta_a.min(),delta_b.min())-.0015,max(delta_a.max(),delta_b.max())+.002)
    for row,a in zip(y,delta_a): ax.annotate(f'{a:+.4f}',(a,row),xytext=(5,-13),textcoords='offset points',size=9,color=COBALT)
    save(fig,'07_feature_justification')

def main():
    s=json.loads((OUT/'statistics.json').read_text()); u=pd.read_csv(OUT/'tables/user_summary.csv'); it=pd.read_csv(OUT/'tables/item_summary.csv',dtype={'band':str})
    histories(s,u); popularity(s,it); ratings(s,u); text_coverage(s,it); timestamp_ties(s,u); calendar_split(s,u); feature_evidence(s)
    with PdfPages(OUT/'eda_figures.pdf') as pdf:
        for _,fig in FIGURES: pdf.savefig(fig)
    manifest=[]
    for name,fig in FIGURES:
        manifest.append({'name':name,'png':f'figures/{name}.png','pdf':f'figures/{name}.pdf','svg':f'figures/{name}.svg'})
        plt.close(fig)
    (OUT/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__': main()
