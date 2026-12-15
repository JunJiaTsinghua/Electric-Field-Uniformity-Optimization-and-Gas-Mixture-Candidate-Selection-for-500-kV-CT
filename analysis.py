from pathlib import Path
import numpy as np,pandas as pd,sys
root=Path(sys.argv[1]).resolve()
a=pd.read_csv('front100.csv',float_precision='round_trip')
a['id']=[r.candidate_id if pd.notna(r.candidate_id) else 'F'+str(r.front_index) for r in a.itertuples()]
w=pd.read_csv(root/'data/reference/AHP_entropy_combined_weights.csv').combined_multiplicative_weight.values
def score(me):
 return a.J_fixed+w[0]*(np.clip((me-1)/4.5,0,1)-a.S_ins)
def rank(me):
 return score(me).where(me>=1.5).rank(ascending=False,method='min')
assert np.max(abs(score(a.M_E)-a.J_fixed))<1.e-9
A=a.alpha_He
mixes=[]
for name,E in [('linear',3-2.1*A),('geometric',3**(1-A)*.9**A),('quadratic',np.sqrt((1-A)*9+A*.81)),('oxygen_lower',3-2.1*A-.3*a.alpha_O2),('oxygen_higher',3-2.1*A+.3*a.alpha_O2)]:
 me=E*a.p_MPa*10/a.Emax_pred_kV_per_mm
 frame=pd.DataFrame(dict(model=name,id=a.id,M_E=me,J=score(me),rank_feasible=rank(me)))
 mixes.append(frame)
 print(name,(me>=1.5).sum(),a.id[rank(me).idxmin()],score(me)[rank(me).idxmin()],rank(me).iloc[1])
pd.concat(mixes).to_csv('mixture_forms.csv',index=False)
data=[]
for name in a.id:
 dir=Path('two')/name
 if not (dir/'R2_0.05/done.csv').exists():continue
 vals=[]
 for level in ['rect_medium','R2_0.1','R2_0.05']:
  d=dir/level
  read=lambda f:pd.read_csv(d/(f+'.csv'))
  uq=read('floating_potential').iloc[0]
  tab=read('peaks')
  done=read('done').iloc[0]
  gas,hv,fp=tab.E_kV_per_mm
  row=dict(id=name,level=level,triangles=done.triangles,dofs=uq.solved_dofs,Gas=gas,HV=hv,Float=fp,r_mm=tab.r_mm[0],z_mm=tab.z_mm[0],U=uq.floating_V_kV,MaxSurface=done.maxSurface)
  assert abs(uq.boundary_max_V_kV-uq.boundary_min_V_kV)<1e-5
  if level!='rect_medium':
   for k in ('offset','hv_profile'):
    q=read(k)
    assert np.isfinite(q.E_kV_per_mm).all()
    if level=='R2_0.1':
     if k=='offset':prof={}
     prof[k]=q.E_kV_per_mm.values
    else:
     row[k+'_change_pct']=100*max(abs(prof[k]-q.E_kV_per_mm.values))/q.E_kV_per_mm.max()
   if level=='R2_0.05':
    for k in ['Gas','HV','Float','U']:row[k+'_change_pct']=100*abs(row[k]/vals[-1][k]-1)
  vals.append(row)
 data+=vals
print('done',len(data))
assert len(data)==300, "Expected all 300 field cases"
b=pd.DataFrame(data);b.to_csv('resolved_fields.csv',index=False)
y=b.iloc[2::3].reset_index(drop=True)
print('maxchanges',y.filter(like='pct').max().to_dict(),(y.Float>=y.HV).sum())
print('thresholds',y[(y.offset_change_pct>1)|(y.HV_change_pct>.2)|(y.Float_change_pct>.5)|(y.Gas_change_pct>.5)|(y.U_change_pct>.05)|(y.hv_profile_change_pct>1)].id.to_list())
a['direct_rect']=b.iloc[::3].MaxSurface.values
a['round_fine']=y.Gas
a['change_pct']=100*(a.round_fine/a.direct_rect-1)
a['vsGP_pct']=100*(a.round_fine/a.Emax_pred_kV_per_mm-1)
a['ME_round']=a.M_E*a.Emax_pred_kV_per_mm/a.round_fine
a['J_round']=score(a.ME_round)
a['rank_round']=rank(a.ME_round)
a['rank_round_67']=a.J_round.where((a.ME_round>=1.5)&(a.candidate_id.notna())).rank(ascending=False)
a.to_csv('rounded_candidates.csv',index=False)
print(a[['change_pct','vsGP_pct','ME_round']].describe())
print(a[a.id.isin(['F27','P01','P21','P22','P54'])|(a.rank_round<=3)|(a.ME_round<1.5)][['id','M_E','direct_rect','round_fine','change_pct','ME_round','J_round','rank_round','rank_round_67']].to_string(index=False))
print('min',a.ME_round.min(),(a.ME_round>=1.5).sum(),(a.round_fine>a.direct_rect).sum(),(a.round_fine>a.Emax_pred_kV_per_mm).sum())
print('actual max discrepancy',max(abs(b.Gas-b.MaxSurface)))
print('GP actual err',max(abs(a.direct_rect-a.Emax_pred_kV_per_mm)))

