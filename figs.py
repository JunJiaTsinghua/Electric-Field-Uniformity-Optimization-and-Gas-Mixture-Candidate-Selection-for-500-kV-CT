import pandas as pd,numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from pathlib import Path
import sys
root=Path(sys.argv[1])
out=Path("figures");out.mkdir(exist_ok=True)
blue="#174c79"; teal="#12685f"; amber="#955111"; ink="#192e42"
plt.rcParams.update({'font.family':'Arial','font.size':11,'mathtext.fontset':'stix','axes.linewidth':.9,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'text.color':ink,'svg.fonttype':'none'})
def save(fig,id):
 for ext,dpi in [('png',440),('svg',144)]:fig.savefig(out/f'{id}.{ext}',dpi=dpi,facecolor='white')
 fig.savefig(out/f'{id}_qa.png',dpi=111,facecolor='white')
 plt.close(fig)
m=pd.read_csv(root/'data/uncertainty/samples.csv.gz',usecols=['candidate_id','M_E'])
fig,ax=plt.subplots(figsize=(7.2,4.93));fig.subplots_adjust(left=.123,right=.984,bottom=.147,top=.96)
for k,col,ls in [('P01','#144d7a','-'),('P21','#3588bf','--'),('P30','#097667','-.'),('P54','#bf7d09',':'),('P02','#bf433e','-'),('P22','#653c95','--')]:
 a=np.sort(m.loc[m.candidate_id==k,'M_E'].values)
 ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',c=col,lw=2,label=k,ls=ls)
ax.set(xlim=(.93,6.7),ylim=(0,1.02),xticks=[1.2,1.5,2,3,4,5,6])
ax.set_xlabel(r'Electric field screening margin $M_{\mathrm{E}}$',fontsize=14)
ax.set_ylabel('Empirical cumulative probability',fontsize=13)
ax.axhline(.05,ls=':',c='#78838d',lw=1)
ax.text(2.32,.063,'5th percentile',fontsize=10,c='#506070')
for x,ls in [(1.2,':'),(1.5,'--')]:ax.axvline(x,color='#414a53',ls=ls,lw=1.15,zorder=0)
for x,y,t in [(1.2,.75,'Percentile threshold  1.2'),(1.5,.58,'Nominal constraint  1.5')]:
 ax.annotate(t,(x,y),(2.06,y-.10),ha='left',fontsize=10.4,arrowprops={'arrowstyle':'->','lw':.85,'color':ink},bbox=dict(facecolor='white',edgecolor='none',alpha=.93,pad=1))
ax.legend(loc='lower right',bbox_to_anchor=(.997,.09),fontsize=10,frameon=False)
save(fig,'fig7')
v=pd.read_csv('morris_ref.csv')
fig,ax=plt.subplots(figsize=(6.7,4.95));fig.subplots_adjust(left=.158,right=.97,top=.96,bottom=.16)
ax.set(xscale='log',yscale='log',xlim=(.016,5),ylim=(.032,3))
ax.axvspan(.016,.1,color='#eef0f4');ax.axvspan(.1,1,color='#f0f7fc');ax.axvspan(1,5,color='#fff4ee')
ax.axvline(.1,ls='--',color='#a93b37',lw=1.1);ax.plot([.045,1.6],[.045,1.6],ls='--',color='#9199a2',lw=1)
for x,t,c in [(.04,'Screened out','#4b5b6b'),(.32,'Retained',blue),(2.15,'Dominant','#963023')]:ax.text(x,2.32,t,ha='center',fontsize=12,c=c)
ax.text(.092,.052,r'$\mu^*=0.10$ kV/mm',rotation=90,color='#7b2928',ha='right',fontsize=10)
for (_,q),label,off in zip(v.iterrows(),[r'$r_{\mathrm{hv}}$',r'$d$',r'$r_{\mathrm{g}}$',r'$l_{\mathrm{m}}$',r'$h_{\mathrm{m}}$',r'$l_{\mathrm{s}}$',r'$\theta_{\mathrm{s}}$'],[(10,4),(-19,-15),(-14,12),(11,1),(9,8),(8,-11),(10,3)]):
 x,y=q.mu_star_kV_per_mm,q.sigma_kV_per_mm
 ax.scatter(x,y,s=86,color='#ad332c' if x>=1 else blue if x>=.1 else '#5f7083',zorder=4)
 ax.annotate(label,(x,y),xytext=off,textcoords='offset points',fontsize=15)
ax.set_xlabel(r'Morris mean absolute effect $\mu^*$ (kV/mm)',fontsize=14)
ax.set_ylabel(r'Elementary-effect dispersion $\sigma$ (kV/mm)',fontsize=14)
ax.grid(which='major',alpha=.28)
save(fig,'fig4a')
v=pd.read_csv('sobol_ref.csv');v=v[v.order==20].iloc[[1,0,3,2]]
fig,ax=plt.subplots(figsize=(6.7,4.98));fig.subplots_adjust(left=.208,right=.97,top=.807,bottom=.22)
left=np.zeros(2)
for i,(lbl,col) in enumerate(zip([r'$d$',r'$r_{\mathrm{hv}}$',r'$l_{\mathrm{m}}$',r'$h_{\mathrm{m}}$'],[blue,'#8ab8da','#c17c09',teal])):
 val=(v.iloc[i][['S1','ST']].astype(float).values / v[['S1','ST']].sum().values)*100
 ax.barh([1,0],val,left=left,height=.44,color=col,label=lbl)
 if i<2:
  for k,yy in enumerate([1,0]):ax.text(left[k]+val[k]/2,yy,f'{val[k]:.2f}%',ha='center',va='center',fontsize=10 if i else 13,c='white' if not i else ink)
 left+=val
ax.set(xlim=(0,100),ylim=(-.6,1.6),yticks=[1,0],yticklabels=[r'First order $S_1$',r'Total effect $S_\mathrm{T}$'])
ax.legend(ncols=4,loc='lower center',bbox_to_anchor=(.48,1.02),frameon=False,fontsize=13,handlelength=1.6,columnspacing=1.2)
ax.set_xlabel('Share of the sum of indices (%)',fontsize=13)
save(fig,'fig4b')
