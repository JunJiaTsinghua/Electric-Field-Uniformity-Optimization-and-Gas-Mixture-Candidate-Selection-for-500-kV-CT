import os,sys
from pathlib import Path
import numpy as np, pandas as pd, moocore
from threadpoolctl import threadpool_limits
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from src.scoring import CandidateEvaluator, Scenario, VARIABLE_BOUNDS
from src.optimization import _settings, costs, _igd_plus, DESIGN, SCORES, SHIFT
root,cfg,w=_settings(root)
out=Path('search');out.mkdir(exist_ok=True)
ev=CandidateEvaluator(root/cfg['surrogate_file'])
class Problem(ElementwiseProblem):
 def __init__(self):
  super().__init__(n_var=7,n_obj=5,n_ieq_constr=5,xl=np.array([VARIABLE_BOUNDS[k][0] for k in DESIGN]),xu=np.array([VARIABLE_BOUNDS[k][1] for k in DESIGN]))
 def _evaluate(self,x,r,*args,**kwargs):
  d=ev.evaluate(x,Scenario())
  r['F']=np.array([-d[k] for k in SCORES[:4]]+[d['S_cost']])
  r['G']=np.array([-d['alpha_He'],d['alpha_He']-.5,1.2-d['M_E'],1.2-d['M_PD'],1.25-d['M_imp']])
dirs=get_reference_directions("das-dennis",5,n_partitions=5)
sel=np.argmax(dirs,axis=0).tolist()
while len(sel)<100:
 d=np.linalg.norm(dirs[:,None,:]-dirs[sel][None,:,:],axis=2).min(1)
 sel.append(int(np.argmax(d)))
dirs=dirs[sel]
np.savetxt(out/'directions.csv',dirs,delimiter=',')
old=pd.read_csv(root/'data/optimization/all_final_fronts.csv',float_precision='round_trip')
old=old[(old.scenario=='baseline') & (old.generations==200)]
def run(seed):
 if (out/f'III_{seed}.csv').exists():return
 alg=NSGA3(pop_size=100,ref_dirs=dirs,eliminate_duplicates=True,crossover=SBX(prob=.9,prob_var=.5,eta=15),mutation=PM(prob=.9,prob_var=1/7,eta=20))
 hist=[]
 def trace(alg):
  x=alg.off
  hist.append(np.c_[x.get('F'),x.get('G')])
 with threadpool_limits(limits=1):
  res=minimize(Problem(),alg,('n_gen',200),seed=seed,callback=trace,verbose=False)
  assert res.algorithm.evaluator.n_eval==20000
  pop=res.pop
  ok=np.all(pop.get('G')<=0,axis=1)
  nd=moocore.is_nondominated(pop.get('F')[ok])
  X=pop.get('X')[ok][nd]
  fr=pd.DataFrame([ev.evaluate(x) for x in X])
  fr['J_fixed']=(1-costs(fr))@w
  np.savez_compressed(out/f'III_{seed}.npz',FG=np.vstack(hist))
  fr.to_csv(out/f'III_{seed}.csv',index=False)
  print(seed,len(X),moocore.hypervolume(costs(fr),ref=cfg['reference_point']),flush=True)
if __name__=='__main__':
 for seed in cfg['baseline_seeds']:run(seed)
 fronts=[]
 for kind in ('II','III'):
  for seed in cfg['baseline_seeds']:
   if kind=='III':
    fr=pd.read_csv(out/f'III_{seed}.csv',float_precision='round_trip')
    fg=np.load(out/f'III_{seed}.npz')['FG']
   else:
    fr=old[old.seed==seed].reset_index(drop=True)
    z=np.load(root/f'data/optimization/evaluation_traces/baseline_seed_{seed}.npz')
    fg=np.c_[z['F'],z['G']][:20000]
   assert len(fg)==20000
   fronts.append((kind,seed,fr,costs(fr),np.all(fg[:,5:]<=0,axis=1).mean()))
 pool=np.vstack([x[3] for x in fronts])
 pool=pool[moocore.is_nondominated(pool)]
 rows=[]
 for k,s,f,c,feas in fronts:
  J=(1-c)@w
  lead=f.iloc[J.argmax()]
  rows.append(dict(algorithm=k,seed=s,evaluations=20000,N=len(c),HV=moocore.hypervolume(c,ref=cfg['reference_point']),IGDplus=_igd_plus(c,pool),feasible=feas,bestJ=J.max(),He=lead.alpha_He,N2=lead.alpha_N2,p=lead.p_MPa))
 df=pd.DataFrame(rows)
 df.to_csv(out/'benchmark.csv',index=False)
 print(len(pool),df.groupby('algorithm').agg(['mean','std','min','max']).T.to_string())
 print('III wins HV',sum(df.HV.values[10:]>df.HV.values[:10]))
