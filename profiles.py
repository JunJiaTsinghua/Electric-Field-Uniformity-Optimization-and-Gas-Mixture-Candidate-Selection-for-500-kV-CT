from pathlib import Path
import numpy as np, pandas as pd
rows=[]
for f in sorted(Path('three/profiles').glob('*.csv')):
 x=pd.read_csv(f)
 assert np.isfinite(x.values).all() and len(x)==4050
 d=pd.read_csv(f.parent.parent/f.name).iloc[0].to_dict()
 for line,group in x.groupby('line'):
  d['path_'+str(line)+'_max']=group.E_kV_mm.max()
 rows.append(d)
assert len(rows)==12
df=pd.DataFrame(rows)
df.to_csv('three_summary.csv',index=False)
print(df[['design','tube','step_mm','path_0_max','path_4_max','Ufloat_kV','gas_kV_mm']].to_string(index=False))
