import numpy as np, pandas as pd,sys,json
from pathlib import Path
from threadpoolctl import threadpool_limits
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from src.scoring import CandidateEvaluator,VALIDATION_RMSE
ev=CandidateEvaluator(root/'models/surrogate/Kriging_Emax_model.joblib').artifact
front=pd.read_csv('front100.csv',float_precision='round_trip').sort_values('front_index')
orig=pd.read_csv(root/'data/uncertainty/samples.csv.gz',float_precision='round_trip')
def sim(r,rng):
 a=[]
 for k in range(2000):
  geo=np.clip(rng.normal([r.r_hv_eq_mm,r.d_mm,r.h_m,r.l_m_mm],[.3,.5,.005,.5]),[50,80,.3,30],[90,160,.65,90])
  mix=np.maximum(np.array([r.alpha_N2,r.alpha_O2,r.alpha_He])+rng.normal(0,.01,size=3),0)
  mix/=mix.sum()
  T=rng.uniform(233,333)
  p=r.p_MPa*(T/293.15)*(1+np.clip(rng.normal(0,.025),-.075,.075))
  err=rng.normal(0,VALIDATION_RMSE)
  fac=np.clip(rng.normal(1,.08),.76,1.24)
  a.append([*geo,*mix,T,p,err,fac])
 df=pd.DataFrame(a,columns=orig.columns[3:14])
 with threadpool_limits(limits=1):
  E=ev['gaussian_process'].predict(ev['input_scaler'].transform(df.iloc[:,:4].values))
 df['Emax_kV_per_mm']=np.maximum(E+df.surrogate_error_kV_per_mm,.1)
 df['Ebd_kV_per_mm']=(3*(df.alpha_N2+df.alpha_O2)+.9*df.alpha_He)*df.p_actual_MPa_closed_volume*10*(293.15/df.temperature_K)*df.gas_model_factor
 df['M_E']=df.Ebd_kV_per_mm/df.Emax_kV_per_mm
 df.insert(0,'sample_id',np.arange(1,2001))
 return df
p1=sim(front[front.candidate_id=='P01'].iloc[0],np.random.default_rng(20260815))
print('replay',abs(orig.M_E[:2000]-p1.M_E).max())
assert abs(orig.M_E[:2000]-p1.M_E).max()<1e-9
res=[]
rng=np.random.default_rng(20261214)
for r in front[front.candidate_id.isna()].itertuples():
 df=sim(r,rng)
 df.insert(0,'candidate_id','F'+str(r.front_index))
 df.insert(2,'seed',20261214)
 res.append(df)
new=pd.concat(res,ignore_index=True)
new.to_csv('extra33.csv.gz',index=False)
allm=pd.concat([orig,new],ignore_index=True)
s=[]
for k,g in allm.groupby('candidate_id'):
 m=g.M_E
 s.append(dict(id=k,n=len(m),mean=m.mean(),sd=m.std(),p05=m.quantile(.05),p95=m.quantile(.95),eta=m.mean()/m.std(),ge12=(m>=1.2).mean(),ge15=(m>=1.5).mean(),lt15=(m<1.5).sum(),delta=abs(m.iloc[:1000].quantile(.05)-m.quantile(.05))))
s=pd.DataFrame(s);s.to_csv('margin100.csv',index=False)
print(s[s.id.isin(['F27','P22','P01'])].to_string(index=False),s[s.lt15>0].to_string(index=False),s.lt15.sum(),(allm.M_E<1.2).sum(),s.describe().T.to_string(),sep='\n')
