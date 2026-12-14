"""Reconcile per-tile counts, summarize all runs and isolate the test-time feedback effect."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
from collections import defaultdict
R=Path('runs');D=Path('data');F=Path('figures')
def get(f):return json.loads(Path(f).read_text(encoding='utf8'))
def read(f):
 with Path(f).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def write(f,l):
 with f.open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,l[0].keys());w.writeheader();w.writerows(l)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
models=['dual','align','feedback','feedback_off','early','sar','opt','five']
seeds=[17,29,43];areas=['南昌','桂林','梧州']
names=['Nanchang','Guilin','Wuzhou'];label=['Dual','Alignment','Feedback','Feedback off','Early fusion','SAR only','Optical only','Three optical']
def tag(m):return label[models.index(m)]
def which(m):return seeds[:1] if m in ['opt','five'] else seeds
def path(m,s):return R/f'pilot_{m.replace("_off","")}_{s}'
def start():
 global mdata,reg
 mdata={(r['model'],int(r['seed']),r['condition']):r for r in read(R/'macro.csv')}
 reg={(r['model'],int(r['seed']),r['condition'],r['group']):r for r in read(R/'regions.csv')}
def vector(m,metric='iou',cond='native',area=None):
 return np.array([float((mdata[m,s,cond] if area==None else reg[m,s,cond,area])[metric]) for s in which(m)])
def overall(m,key='iou',cond='native',ar=None):return np.mean(vector(m,key,cond,ar))
def run():
 start()
 assert len(mdata)==80 and len(reg)==320
 manifest={r['id']:r for r in read(D/'manifest.csv') if r['split']=='test'}
 check=[];summary=[];diff=[];tog={};runs=[]
 for m in models:
  for seed in which(m):
   run=path(m,seed)
   fn='test_off' if m.endswith('off') else 'test'
   e=get(run/(fn+'.json'));c=get(run/'complete.json');s=get(run/'setup.json')
   assert e['weights']==sha(run/'best.pt') and e['eval_sha']==sha('src/evaluate.py') and s['model']==sha('src/model.py') and s['training']==sha('src/train.py') and s['data']==sha(D/'manifest.csv')
   if fn=='test':runs.append(dict(model=m,seed=seed,params=c['params'],validation_iou=c['val'],epoch=e['epoch'],threshold=e['thr'],seconds=c['seconds'],weights=e['weights']))
   tile=read(run/(fn+'_tiles.csv'));assert len(tile)==4*len(manifest)
   for cond in ('native','shift0','shift4','shift8'):
    sub={z['id']:z for z in tile if z['condition']==cond}
    assert set(manifest)==set(sub)
    if cond=='native':
     assert all(int(z['tp'])+int(z['fn'])==int(manifest[k]['n_positive']) for k,z in sub.items())
     empty=[v for k,v in sub.items() if int(manifest[k]['n_positive'])==0]
     if m=='feedback':tog[seed]=sub
     if m=='feedback_off':
      norm=[np.hypot(float(o['dx'])-float(sub[k]['dx']),float(o['dy'])-float(sub[k]['dy'])) for k,o in tog[seed].items()]
      diff.append(dict(seed=seed,median_px=np.median(norm),p95_px=np.percentile(norm,95),max_px=max(norm),mean_px=np.mean(norm),iou_on_minus_off=float(mdata['feedback',seed,cond]['iou'])-float(mdata[m,seed,cond]['iou'])))
    scores=[]
    for a in areas:
     r=reg[m,seed,cond,a]
     totals=[sum(int(v[q]) for v in sub.values() if v['group']==a) for q in ('tp','fp','fn','tn')]
     assert totals==[int(r[q]) for q in ('tp','fp','fn','tn')]
     scores.append(totals[0]/sum(totals[:3]))
    assert abs(np.mean(scores)-float(mdata[m,seed,cond]['iou']))<1.e-10
   nat=reg[m,seed,'native','POOLED'];ins=reg[m,seed,'shift0','POOLED']
   count=lambda k:sum(int(k[a]) for a in ('tp','fp','fn','tn'))
   check.append(dict(model=m,seed=seed,n_empty=len(empty),empty_FP_pixels=sum(int(t['fp']) for t in empty),empty_total=sum(int(t['fp'])+int(t['tn']) for t in empty),omitted_pixel_share=1-count(ins)/count(nat),omitted_FP_share=1-int(ins['fp'])/max(int(nat['fp']),1),omitted_positive_share=1-(int(ins['tp'])+int(ins['fn']))/(int(nat['tp'])+int(nat['fn']))))
  row=dict(model=m,n=len(which(m)))
  for k in ('iou','f1','precision','recall','bf1'):
   v=vector(m,k);row[k]=np.mean(v);row[k+'_sd']=np.std(v,ddof=1) if len(v)>1 else ''
  for a,t in zip(areas,names):row[t]=overall(m,ar=a)
  for t in ['shift0','shift4','shift8']:
   row[t]=overall(m,cond=t)
   if t!='shift0':row[t+'_epe']=overall(m,'epe',t) if m in ['align','feedback','feedback_off'] else ''
  summary.append(row)
 assert all(np.allclose(vector('sar',cond=c),vector('sar',cond='shift0')) for c in ['shift4','shift8'])
 assert len(runs)==17 and len(check)==20
 write(R/'summary.csv',summary);write(R/'training.csv',runs);write(R/'support_check.csv',check);write(R/'toggle.csv',diff)
 pairs=[]
 for a,b in [('feedback','align'),('feedback','dual'),('feedback','feedback_off'),('early','sar'),('dual','sar')]:
  for area in [None]+areas:
   d=vector(a,area=area)-vector(b,area=area)
   pairs.append(dict(a=a,b=b,region=area or 'MACRO',seed17=d[0],seed29=d[1],seed43=d[2],mean_delta=d.mean(),positive_seeds=int((d>0).sum())))
 write(R/'contrasts.csv',pairs)
 print('model iou sd f1 bf1 NC GL WZ matched0 matched4 matched8 mean_EPE8')
 for r in summary:print(r['model'],*[round(r[q],5) if r[q]!='' else '-' for q in 'iou iou_sd f1 bf1 Nanchang Guilin Wuzhou shift0 shift4 shift8 shift8_epe'.split()])
 print('reconciled 20 x 495 x 4 test rows, 17 training runs and 3 inference switches.')
if __name__=='__main__':run()
