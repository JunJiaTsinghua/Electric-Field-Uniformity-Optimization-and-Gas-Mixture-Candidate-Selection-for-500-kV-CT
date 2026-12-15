from pathlib import Path
from zipfile import ZipFile
import csv,io,hashlib,argparse
parser=argparse.ArgumentParser(description="Check S1, regenerate the review tables from saved data without launching COMSOL.")
parser.add_argument("s1_zip",type=Path)
parser.add_argument("--out",type=Path,default=Path("review_tables"))
args=parser.parse_args()
wd=args.out
wd.mkdir(parents=True,exist_ok=False)
s1=ZipFile(args.s1_zip)
def get(name):
    return s1.read(next(x for x in s1.namelist() if x.endswith(name))).decode("utf-8-sig")
def read(name):
    return list(csv.DictReader(io.StringIO(get(name))))
import numpy as np
import gzip
def save(filename,rows):
 with open(wd/filename,'w',newline='',encoding='utf-8-sig') as f:
  out=csv.DictWriter(f,fieldnames=rows[0].keys())
  out.writeheader()
  out.writerows(rows)
for r in read("CHECKSUMS.csv"):
 assert hashlib.sha256(s1.read(r['path'])).hexdigest().lower()==r['sha256'].lower(),r['path']
print('S1',len(read('CHECKSUMS.csv')))
allc=read('Pareto_final_front_all.csv')
sub=read('Pareto_67_complete.csv')
weights=read('AHP_entropy_combined_weights.csv')
w=np.array([float(x['combined_multiplicative_weight']) for x in weights])
w0=np.array([float(x['AHP_weight']) for x in weights])
def arr(rows,cols):
 return np.array([[float(r[k]) for k in cols.split()] for r in rows])
B=arr(allc,'S_ins S_th S_det S_env S_cost')
B[:,4]=1-B[:,4]
def recombine(Y):
 X=(Y-Y.min(0))/np.ptp(Y,axis=0)+1e-12
 P=X/X.sum(0)
 D=1+(P*np.log(P)).sum(0)/np.log(len(X))
 return D*w0/(D@w0)
design='r_hv_eq_mm d_mm h_m l_m_mm alpha_N2 alpha_O2 alpha_He p_MPa'
A=arr(allc,design)
C=arr(sub,design)
matches=np.max(abs(C[:,None,:]-A[None,:,:]),2)<1.e-10
assert (matches.sum(1)==1).all() and (matches.sum(0)<=1).all()
idx=np.where(matches)[1]
ids={i:r['candidate_id'] for i,r in zip(idx,sub)}
assert np.max(abs(recombine(B[idx])-w))<1e-10
assert np.max(abs((B@w)[idx]-arr(sub,'J_combined')[:,0]))<1e-10
w100=recombine(B)
print('w100',w100)
J=B@w
J2=B@w100
rank=lambda x:(-x).argsort().argsort()+1
print('top')
for i in J.argsort()[::-1][:6]:
 print(allc[i]['front_index'],ids.get(i),J[i],J2[i],rank(J2)[i],A[i],allc[i]['M_E'])
print('new leader',allc[J2.argmax()]['front_index'],J2.max())
print('p01',allc[idx[0]]['front_index'],J[idx[0]],J2[idx[0]],rank(J2)[idx[0]])
front=[dict(rank_fixed=int(rank(J)[i]),front_index=r['front_index'],candidate_id=ids.get(i,''),J_fixed=J[i],rank_reestimated_100=int(rank(J2)[i]),J_reestimated_100=J2[i],**{k:r[k] for k in (design+' Emax_pred_kV_per_mm M_E S_ins S_th S_det S_env S_cost').split()}) for i,r in enumerate(allc)]
save('front100.csv',sorted(front,key=lambda x:x['rank_fixed']))
trials=[]
for t,s,g in [(.21,.04,.15),(.21,.04,0),(.21,.04,.075),(.21,.04,.30),(.20,.04,.15),(.22,.04,.15),(.21,.02,.15),(.21,.06,.15)]:
 Y=B.copy()
 Y[:,3]=1-g*np.clip((A[:,5]-t)/s,0,1)
 K=Y@w
 if g==.15 and t==.21 and s==.04:assert np.allclose(K,J)
 for name,select in [('67',idx),('100',np.arange(len(A)))]:
  k=select[K[select].argmax()]
  trials.append(dict(pool=name,threshold=t,width=s,gamma=g,front_index=allc[k]['front_index'],candidate_id=ids.get(k,''),He_pct=A[k,6]*100,J_new=K[k],P01_rank=int((K[select]>K[idx[0]]).sum()+1)))
print('oxy',*[list(x.values()) for x in trials],sep='\n')
save('oxygen.csv',trials)
smap={r['candidate_id']:[] for r in sub}
with gzip.open(s1.open('data/uncertainty/samples.csv.gz'),'rt',encoding='utf-8-sig') as f:
 for row in csv.DictReader(f):
  m=float(row['M_E'])
  assert abs(m-float(row['Ebd_kV_per_mm'])/float(row['Emax_kV_per_mm']))<1e-10
  assert int(row['pass_ME_ge_1p2'])==int(m>=1.2)
  seq=smap[row['candidate_id']]
  assert int(row['sample_id'])==1+len(seq)
  seq.append(m)
mcs=[]
for pid,seq in smap.items():
 M=np.asarray(seq)
 assert len(M)==2000
 mcs.append(dict(candidate_id=pid,n=len(M),mean=M.mean(),sd=M.std(ddof=1),p05=np.quantile(M,.05),p95=np.quantile(M,.95),min=M.min(),n_ge_1p2=int((M>=1.2).sum()),p_ge_1p2=(M>=1.2).mean(),n_ge_1p5=int((M>=1.5).sum()),p_ge_1p5=(M>=1.5).mean(),n_lt_1p5=int((M<1.5).sum())))
print('MC_SUM',len(smap),sum(x['n_ge_1p2'] for x in mcs),sum(x['n_ge_1p5'] for x in mcs),sum(x['n_lt_1p5'] for x in mcs))
for x in mcs:
 if x['n_lt_1p5']>0 or x['candidate_id']=='P01':print(list(x.values()))
save('margin67.csv',mcs)
v=read('Kriging_validation_30_COMSOL.csv')
predpath=Path(__file__).with_name('validation_predictions.csv')
pred=list(csv.DictReader(predpath.open(encoding='utf-8-sig')))
assert len(v)==len(pred)==30
gps=[]
for x,y in zip(v,pred):
 assert all(abs(float(x[k])-float(y[k]))<1e-10 for k in x if k!='split')
 o=float(x['Emax_kV_per_mm'])
 mu,s=map(float,[y['Emax_predicted_kV_per_mm'],y['prediction_std_kV_per_mm']])
 gps.append(dict(index=x['index'],comsol=o,mu=mu,std=s,lower95=mu-1.96*s,upper95=mu+1.96*s,covered=int(abs(o-mu)<=1.96*s),z=(o-mu)/s))
print('PI',sum(g['covered'] for g in gps),sorted(gps,key=lambda g:-abs(g['z']))[:3])
print('RMSE', np.sqrt(np.mean([(x['comsol']-x['mu'])**2 for x in gps])))
save('interval30.csv',gps)

import moocore
a=1-B
b=a[idx]
t=(a-a.min(0))/np.ptp(a,axis=0)
sel=[t.sum(1).argmin(),t.sum(1).argmax()]
dist=np.linalg.norm(t[:,None,:]-t[None,:,:],axis=2)
while len(sel)<100:
 d=dist[:,sel].min(1)
 d[sel]=-1.
 sel.append(d.argmax())
assert np.array_equal(sel[:67],idx)
def hv(x):return float(moocore.hypervolume(x,ref=[1.1]*5))
refHV=hv(a)
curve=[]
for n in range(2,101):
 keep=sel[:n]
 val=hv(a[keep])
 curve.append(dict(count=n,last_added_front_index=allc[keep[-1]]['front_index'],HV=val,HV_share=val/refHV,best_J_fixed=max(J[keep]),best_front_index=allc[keep[np.argmax(J[keep])]]['front_index']))
save("subset_HV.csv",curve)
print("HV",curve[65],curve[68],curve[-1])
assert allc[J.argmax()]['front_index']=='27' and sel.index(J.argmax())+1==70
assert sum(m['n_lt_1p5'] for m in mcs)==704
assert {g['index'] for g in gps if not g['covered']}=={'10','12'}
