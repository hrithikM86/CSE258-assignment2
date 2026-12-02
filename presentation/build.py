"""Editable PowerPoint + matched PDF/PNG proofs + timed two-speaker script."""
from pathlib import Path
import sys,json,hashlib,textwrap,re,io
sys.path.insert(0,str(Path(__file__).parent))
from content import SLIDES
from bs4 import BeautifulSoup
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager
from PIL import Image,ImageDraw
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'presentation'; (OUT/'assets').mkdir(exist_ok=True); (OUT/'previews').mkdir(exist_ok=True)
WORKBOOK=Path('/Users/vanshikwaghela/Downloads/workbook.html')
soup=BeautifulSoup(WORKBOOK.read_text(),'html.parser'); blocks=[p.get_text() for p in soup.find_all('pre')]
def block(term): return next(b for b in blocks if term in b)
def excerpt(text,start,end):
 lines=text.splitlines(); a=next(i for i,l in enumerate(lines) if start in l); b=next(i for i in range(a+1,len(lines)) if end in lines[i]); return lines[a:b+1],a+1
codes={}
codes['attention']=excerpt(block('class SASRecBlock'),'        q = split_heads','        weights = torch.softmax')
codes['loss']=excerpt(block('def loss_for_batch'),'    count = negatives.shape[-1]','    ).mean()')
codes['confidence']=excerpt(block('class SemanticMixture'),'            with torch.no_grad():','                counts = torch.floor')
codes['ranking']=excerpt(block('def rank_targets'),'        history_columns =','    return 1 +')
# Ranking excerpt includes intervening definitions? Bound by first return, 12 lines.
for key,(lines,start) in codes.items():
 (OUT/'assets'/f'{key}_excerpt.txt').write_text('\n'.join(lines)+'\n')
# Source-backed results table from workbook, not an independently edited list.
results=None
for table in soup.find_all('table'):
 headers=[x.get_text(' ',strip=True) for x in table.find_all('th')]
 if 'Test NDCG@10' in headers and 'Family' in headers:
  rows=[[x.get_text(' ',strip=True) for x in tr.find_all('td')] for tr in table.find_all('tr') if tr.find_all('td')]
  results=pd.DataFrame(rows,columns=headers); break
assert results is not None
results.to_csv(OUT/'assets/workbook_results.csv',index=False)
# Strong typography and a restricted editorial palette.
INK='#131F2B'; PAPER='#FBFAF6'; BLUE='#2347D8'; ORANGE='#EF4823'; LIME='#B9CE20'; MUTED='#8B97A4'; WHITE='#FFFFFF'
fontpath=Path('/System/Library/Fonts/Avenir Next.ttc')
if fontpath.exists(): font_manager.fontManager.addfont(str(fontpath))
plt.rcParams['font.family']=['Avenir Next','DejaVu Sans']; plt.rcParams['pdf.fonttype']=42
plt.rcParams['figure.max_open_warning']=0
fig,ax=plt.subplots(figsize=(12,5.5),facecolor=PAPER); ax.set_facecolor(PAPER)
df=results.copy(); df['score']=pd.to_numeric(df['Test NDCG@10']); df=df.sort_values('score')
short={'gSASRec + text + ratings':'gSASRec + text + ratings','gSASRec + confidence-adaptive sampling':'+ confidence adaptation','gSASRec + fixed semantic mixture':'+ fixed semantic','gSASRec + curriculum sampling':'+ curriculum'}
colors=[LIME if 'text + ratings' in n and f=='SASRec' else BLUE if f=='SASRec' else ORANGE for n,f in zip(df.Model,df.Family)]
ax.barh([short.get(n,n) for n in df.Model],df.score,color=colors,height=.68)
for i,value in enumerate(df.score): ax.text(value+.0005,i,f'{value:.4f}',va='center',fontsize=10,color=INK)
ax.set_xlim(0,.052); ax.set_xlabel('Test NDCG@10 · full catalog · seed 42'); ax.spines[['top','right','left']].set_visible(False); ax.grid(axis='x',alpha=.15); ax.set_axisbelow(True); fig.tight_layout(); fig.savefig(OUT/'assets/results.png',dpi=220); plt.close(fig)
# Appendix is available for reference, not part of the timed recording.
appendix=[dict(title='Full scorecard: validation and test',kicker='APPENDIX / REFERENCE ONLY',body=[],talk='Reference slide; outside the timed script.',kind='table',asset=None),dict(title='Shared settings and fair-comparison limits',kicker='APPENDIX / REPRODUCTION',body=['50 dimensions · length 50 · two blocks · one head · dropout 0.5','Adam 0.001 · betas (0.9, 0.98) · batch 128 · patience 20','Seed 42 · up to 201 epochs · full catalog · all training positives excluded','Eight unique suite runs; uniform control reuses gSASRec.'],talk='Reference only. Different model-family tuning histories and previously inspected tests limit causal comparisons.',kind='cards',asset=None),dict(title='References behind the experiment',kicker='APPENDIX / RELATED WORK',body=['Kang & McAuley (2018), Self-Attentive Sequential Recommendation. arXiv:1808.09781','Petrov & Macdonald (2023), gSASRec. arXiv:2308.07192','Rendle et al. (2009), Bayesian Personalized Ranking. arXiv:1205.2618','Rendle et al. (2010), Factorizing Personalized Markov Chains; Rendle (2010), Factorization Machines.','McAuley Amazon product data; course recommendation, temporal, and content/structure lectures.'],talk='The workbook contains linked references and implementation provenance. No claim of a first-ever semantic sampler or state-of-the-art benchmark result.',kind='cards',asset=None),dict(title='Rubric coverage, at a glance',kicker='APPENDIX / SUBMISSION',body=['TASK · slides 2–3, 9, 20–22','EDA & PREPROCESSING · slides 4–9','MODELING & CODE · slides 10–19','EVALUATION & RESULTS · slides 20–27','RELATED WORK & INTERPRETATION · slides 10, 28–31','Submit workbook.html + video_url.txt; peer responses follow separately.'],talk='Final delivery checks: readable HTML with outputs, public recording link, approximately twenty minutes; peer grading is a separate later requirement.',kind='cards',asset=None)]
# Exactly 10 minutes per speaker, weighted by spoken word count and a visual pause.
for i,d in enumerate(SLIDES):
 d['speaker']='Vanshik' if i<8 or 15<=i<22 else 'Hrithik'; d['talk']=re.sub(r'^(Vanshik|Hrithik):\s*','',d['talk']); d['words']=len(d['talk'].split())
for speaker in ('Vanshik','Hrithik'):
 group=[d for d in SLIDES if d['speaker']==speaker]; total=sum(d['words'] for d in group)
 seconds=[round(600*d['words']/total) for d in group]; seconds[-1]+=600-sum(seconds)
 for d,t in zip(group,seconds): d['seconds']=t
prs=Presentation(); prs.slide_width=Inches(16); prs.slide_height=Inches(9)
proofs=[]; audit=[]
NMAIN=len(SLIDES)
SLIDES[3]['kind']='stats'
SLIDES[8]['kind']='pipeline'
SLIDES[11]['kind']='pipeline'
SLIDES[23]['kind']='budget'
SLIDES[24]['kind']='features'
SLIDES[25]['kind']='negative'
def rgb(h): return RGBColor.from_string(h.lstrip('#'))
def make(d,i):
 dark=d['kind']=='hero' or i in (1,9,11,15,21,27,28)
 bg=INK if dark else PAPER; fg=PAPER if dark else INK; accent=LIME if dark else BLUE
 slide=prs.slides.add_slide(prs.slide_layouts[6]); slide.background.fill.solid(); slide.background.fill.fore_color.rgb=rgb(bg)
 fig=plt.figure(figsize=(16,9),facecolor=bg); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,16); ax.set_ylim(9,0); ax.axis('off')
 def rect(x,y,w,h,color):
  sh=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h)); sh.fill.solid(); sh.fill.fore_color.rgb=rgb(color); sh.line.fill.background(); ax.add_patch(plt.Rectangle((x,y),w,h,color=color))
 def text(x,y,w,h,content,size=24,color=fg,bold=False,font='Avenir Next',wrap=True):
  box=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=box.text_frame; tf.word_wrap=False; tf.margin_left=0; tf.margin_right=0; tf.margin_top=0; tf.margin_bottom=0
  # Pre-wrap shared text for consistency between editable PPT and PDF proof.
  chars=max(12,int(w*72/(size*.53)))
  lines=[]
  for line in content.split('\n'):
   lines.extend(textwrap.wrap(line,width=chars,break_long_words=False,break_on_hyphens=False) if wrap and line else [line])
  for k,line in enumerate(lines):
   p=tf.paragraphs[0] if k==0 else tf.add_paragraph(); p.text=line; p.font.name=font; p.font.size=Pt(size); p.font.bold=bold; p.font.color.rgb=rgb(color); p.space_after=Pt(0)
  ax.text(x,y,'\n'.join(lines),fontsize=size,fontfamily=[font,'DejaVu Sans'],color=color,weight='bold' if bold else 'normal',va='top',linespacing=1.2)
  audit.append({'slide':i+1,'text':content[:70],'lines':len(lines),'height_inches':h,'estimated_height_inches':len(lines)*size*1.2/72})
  return box
 def picture(path,x,y,w,h):
  image=Image.open(path); iw,ih=image.size; scale=min(w/iw,h/ih); pw,ph=iw*scale,ih*scale; px=x+(w-pw)/2; py=y+(h-ph)/2
  slide.shapes.add_picture(str(path),Inches(px),Inches(py),width=Inches(pw),height=Inches(ph)); ax.imshow(image,extent=(px,px+pw,py+ph,py),aspect='auto')
 rect(.55,.46,.1,.22,accent); text(.8,.42,13,.35,d['kicker'],12,accent,True)
 text(.65,1.04,14.7,(2.8 if d['kind']=='hero' else 1.4),d['title'],42 if d['kind']!='hero' else 64,fg,True)
 text(.65,8.54,13,.23,'CSE 258  /  BEAUTY  /  '+('WORKBOOK-ALIGNED • CORRECTED SUITE • SEED 42' if i<NMAIN else 'TECHNICAL APPENDIX'),9,MUTED)
 text(14.5,8.4,1,.4,f'{i+1:02d}',19,accent,True)
 if i<NMAIN: text(12.4,.42,2.9,.3,f'{d["speaker"].upper()}  /  {d["seconds"]}s',10,MUTED)
 kind=d['kind']
 if kind=='hero':
  rect(11.8,3.0,3.55,4.7,BLUE); text(12.08,3.25,3,2.8,('12,101\npossible\nnext items' if i==0 else 'Evidence\nbefore\nclaims'),33,WHITE,True)
  for j,body in enumerate(d['body']): text(.75,4.15+j*1.1,10.4,1.05,body,25,fg)
 elif kind=='stats':
  for j,(number,label) in enumerate([('198,502','observed reviews'),('22,363','users'),('12,101','catalog products'),('0.057%','training matrix density')]):
   x=.8+(j%2)*7.6; y=2.75+(j//2)*2.5
   text(x,y,7,1.1,number,66,BLUE if j%2==0 else ORANGE,True)
   text(x,y+1.18,7,.6,label,23,fg)
 elif kind=='pipeline':
  items=([('TRAIN','Earlier reviews'),('VALIDATE','Penultimate review'),('TEST','Final review')]
         if i==8 else [('EMBED','IDs + positions'),('ENCODE','Causal attention × 2'),('RANK','Shared item table')])
  for j,(label,desc) in enumerate(items):
   x=.8+j*5.0; rect(x,3.1,4.4,2.3,[BLUE,ORANGE,'#647500'][j]); text(x+.25,3.35,3.9,.5,label,24,WHITE,True); text(x+.25,4.12,3.9,1,desc,25,WHITE)
   if j<2: text(x+4.5,3.7,.6,.8,'›',42,fg,True)
  text(.9,6.15,14,1.2,'Validation selects settings. Test adds the validation interaction to the observed history.' if i==8 else '50-dimensional states · length 50 · one head · same backbone across the suite',26,fg)
 elif kind in ('budget','features','negative'):
  data={'budget':([('BCE / 1 negative',.025249),('BCE / 32 negatives',.042522),('gBCE / 32 negatives',.042350)],'Budget and candidate-sum loss scale change together.'),
        'features':([('gSASRec',.042350),('+ text',.044447),('+ text + ratings',.045469)],'Text wins validation. Text + ratings wins observed test.'),
        'negative':([('Uniform',.042350),('Confidence',.039130),('Fixed',.032502),('Curriculum',.032438)],'All semantic variants trail the uniform control.')}[kind]
  for j,(label,value) in enumerate(data[0]):
   y=2.8+j*1.05; text(.8,y,3.5,.55,label,23,fg); rect(4.5,y+.05,value/.05*8.5,.5,BLUE if j==0 else ORANGE); text(4.65+value/.05*8.5,y,2,.6,f'{value:.5f}',24,fg,True)
  text(.8,7.45,14,.65,data[1],21,fg,True)
 elif kind=='image':
  source=ROOT/'eda/vanshik/figures'/f'{d["asset"]}.png'; image=Image.open(source); image.crop((0,340,image.width,1740)).save(OUT/'assets'/f'{d["asset"]}_crop.png'); picture(OUT/'assets'/f'{d["asset"]}_crop.png',.5,2.2,15,5.9)
  text(.7,8.05,14,.3,'Source: workbook §2 / Vanshik EDA. Full captions and assumptions are in the workbook.',11,MUTED)
 elif kind=='chart': picture(OUT/'assets/results.png',.35,2.05,15.1,6.2)
 elif kind=='code':
  rect(.65,2.42,10.55,5.65,'#101923'); lines,start=codes[d['asset']]; common=min(len(l)-len(l.lstrip()) for l in lines if l.strip()); code='\n'.join(f'{start+j:3}  '+l[common:] for j,l in enumerate(lines))
  code='\n'.join('\n'.join(textwrap.wrap(line,72,subsequent_indent='     ',break_long_words=False,break_on_hyphens=False)) for line in code.splitlines())
  text(.9,2.7,10,5.1,code,min(15.5,10*72/(max(map(len,code.splitlines()))*.61)),'#DFE9F2',False,'DejaVu Sans Mono',False)
  for j,b in enumerate(d['body']):
   text(11.6,2.65+j*1.65,3.55,1.5,f'{j+1:02d}\n'+b,18,fg,True)
  text(.75,8.12,14,.25,'Exact contiguous excerpt from supplied workbook.html • full source and context remain in the workbook.',10,MUTED)
 elif kind=='table':
  table=results; headers=['Model','Val NDCG','Test Recall','Test NDCG']; widths=[8.5,2,2,2]
  for j,h in enumerate(headers): text(.75+sum(widths[:j]),2.35,widths[j],.3,h,14,BLUE,True)
  for row,(_,r) in enumerate(table.iterrows()):
   vals=[r.Model,r['Val NDCG@10'],r['Test Recall@10'],r['Test NDCG@10']]
   for j,v in enumerate(vals): text(.75+sum(widths[:j]),2.85+row*.365,widths[j],.32,str(v),12,fg)
 else:
  n=len(d['body']); cols=2 if n<=4 else 1; rows=(n+cols-1)//cols; gap=.3; cw=7.1 if cols==2 else 14.5; ch=min(2.35,5.55/rows-.15)
  for j,b in enumerate(d['body']):
   x=.75+(j%cols)*(cw+gap); y=2.55+(j//cols)*(ch+.25); rect(x,y,.055,ch,accent if j%2==0 else ORANGE)
   text(x+.23,y+.12,cw-.45,ch-.1,b,25 if cols==2 else 23,fg,bold=False)
 notes=d.get('talk',''); slide.notes_slide.notes_text_frame.text=f'{d.get("speaker","APPENDIX")} | {d.get("seconds",0)} seconds\n\n'+notes
 fig.savefig(OUT/'previews'/f'{i+1:02d}.png',dpi=100); proofs.append(fig)
for i,d in enumerate(SLIDES+appendix): make(d,i)
prs.save(OUT/'Beauty_Recommenders.pptx')
with PdfPages(OUT/'Beauty_Recommenders.pdf') as pdf:
 for fig in proofs: pdf.savefig(fig); plt.close(fig)
script=['# Two-speaker recording script','', '31 main slides · target 20:00 · Vanshik 10:00 / Hrithik 10:00. Appendix slides 32–35 are not timed. Timings are rehearsal targets, not a guarantee of speech speed. Read naturally, pause to point at visuals, and rehearse once before recording.','']
elapsed=0; timing=[]
for i,d in enumerate(SLIDES):
 fmt=lambda seconds:f'{seconds//60:02d}:{seconds%60:02d}'
 script += [f'## Slide {i+1:02d} · {d["title"].replace(chr(10)," ")}','',f'**{d["speaker"]} | {fmt(elapsed)}–{fmt(elapsed+d["seconds"])} | {d["seconds"]} seconds**','',d['talk'],'']
 timing.append({'slide':i+1,'speaker':d['speaker'],'start_seconds':elapsed,'duration_seconds':d['seconds'],'words':d['words']}); elapsed+=d['seconds']
(OUT/'SCRIPT.md').write_text('\n'.join(script)+'\n'); (OUT/'timing.json').write_text(json.dumps(timing,indent=2)+'\n')
(OUT/'slide_content.json').write_text(json.dumps(SLIDES+appendix,indent=2)+'\n')
(OUT/'workbook_provenance.json').write_text(json.dumps({'filename':WORKBOOK.name,'sha256':hashlib.sha256(WORKBOOK.read_bytes()).hexdigest(),'pre_blocks':len(blocks),'code_excerpts':{k:{'first_line':v[1],'lines':len(v[0]),'sha256':hashlib.sha256(('\n'.join(v[0])+'\n').encode()).hexdigest()} for k,v in codes.items()},'results_source':'First workbook results table with Model, Family and Test NDCG@10 columns','no_workbook_modification':True},indent=2)+'\n')
sheet=Image.new('RGB',(1600,((len(SLIDES)+len(appendix)+3)//4)*245),PAPER)
for i,p in enumerate(sorted((OUT/'previews').glob('*.png'))):
 im=Image.open(p).convert('RGB'); im.thumbnail((395,222)); sheet.paste(im,((i%4)*400,(i//4)*245))
sheet.save(OUT/'contact_sheet.jpg',quality=90)
# Layout warning only; the exported render is also inspected manually.
overflow=[a for a in audit if a['estimated_height_inches']>a['height_inches']+.18]
(OUT/'validation.json').write_text(json.dumps({'slides':len(prs.slides),'main_slides':len(SLIDES),'appendix_slides':len(appendix),'script_seconds':elapsed,'speaker_seconds':{s:sum(d['seconds'] for d in SLIDES if d['speaker']==s) for s in ('Vanshik','Hrithik')},'spoken_words':sum(d['words'] for d in SLIDES),'layout_warnings':overflow},indent=2)+'\n')
print((OUT/'validation.json').read_text())
