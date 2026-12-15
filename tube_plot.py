"""Figure A of Supplementary Data S2. Run in the extracted S2 directory."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
plt.rcParams.update({'font.family':'Arial','font.size':11,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'mathtext.fontset':'stix','svg.fonttype':'none'})
folder=Path('figures')
folder.mkdir(exist_ok=True)
navy='#122e46'
gray='#405568'
teal='#076964'
rust='#b54215'
line='#c8d2db'
fig=plt.figure(figsize=(10.3,9.7))
fig.text(.075,.955,'SUPPLEMENTARY DATA S2     /     FIGURE A',color=teal,weight='bold',size=10)
fig.text(.075,.91,'Field redistribution near a grounded lead tube',weight='bold',color=navy,size=20)
fig.text(.075,.878,'Three-dimensional calculations with 2 mm rounded electrode ends at the same applied voltage.',color=gray,size=11.5)
ax=fig.add_axes([.083,.54,.45,.275])
ax.set_aspect('equal')
ax.add_patch(Rectangle((75,-32),9.5864,64,facecolor='#dbe5ee',edgecolor=navy))
ax.add_patch(FancyBboxPatch((120,-15.936),4,31.872,boxstyle='round,pad=0,rounding_size=2',facecolor='#a7bbcb',edgecolor=navy))
th=np.linspace(0,np.pi,241)
ax.fill(np.r_[155,165-10*np.cos(th),175],np.r_[-32,10*np.sin(th),-32],facecolor='#dbe5ee',edgecolor=navy)
ax.plot([85.5864]*2,[-32,32],lw=2,color=teal)
ax.plot(165-11*np.cos(th),11*np.sin(th),lw=2,color=rust)
ax.text(80,-19,'HV',rotation=90,va='center',ha='center',color=navy,weight='bold',size=10)
ax.text(122,20,'Floating electrode',ha='center',color=navy,size=10)
ax.text(165,-12,'Lead\ntube',color=navy,ha='center',va='center',weight='bold',size=10)
ax.text(88,5,'Path 0',color=teal,weight='bold',size=10)
ax.text(165,15,'Path 4',ha='center',color=rust,weight='bold',size=10)
ax.set(xlim=(75,183),ylim=(-32,32),xlabel='Distance from CT axis, x (mm)',ylabel=r'Height from electrode center, $z-z_m$ (mm)')
ax.set_title('(a)   P01 section on the side facing the tube',loc='left',color=navy,weight='bold',size=11.5,pad=10)
fig.text(.589,.819,'Matched sampling paths',color=navy,size=12,weight='bold')
fig.text(.589,.78,'Path 0    |    High-voltage side',color=teal,weight='bold',size=11)
fig.text(.589,.716,'The line runs 1 mm from the high-voltage\nelectrode, from z = 25 to 475 mm. Panel (a)\nshows the section around the tube cap.',color=gray,linespacing=1.4,size=10.5)
fig.text(.589,.673,'Path 4    |    Tube cap',color=rust,weight='bold',size=11)
fig.text(.589,.589,'An arc of radius 11 mm follows the cap.\nThe angle starts on the inner side, nearest\nthe floating electrode. Both paths use the\nsame coordinates with and without the tube.',color=gray,linespacing=1.4,size=10.5)
for j,(k,title) in enumerate([(0,'(b)   High-voltage side'),(4,'(c)   Tube cap')]):
 a=fig.add_axes([.085+j*.484,.201,.371,.224])
 a.grid(axis='y',color=line,alpha=.7,linewidth=.65)
 a.set_axisbelow(True)
 a.set_title(title,loc='left',weight='bold',color=navy,size=12,pad=10)
 for label,ls in [('P01','solid'),('F27',(0,(4,2)))]:
  for kind,col in [('lead',rust),('plain',teal)]:
   t=pd.read_csv('three/profiles/'+label+'_'+kind+'_1.2.csv')
   t=t[t.line==k]
   a.plot(t.z_mm.to_numpy() if k==0 else np.linspace(0,180,len(t)),t.E_kV_mm,lw=1.65 if ls=='solid' else 1.5,ls=ls,color=col,label=label+(' with tube' if kind=='lead' else ' without tube'))
 a.set_ylabel('Electric field (kV/mm)')
 if k==0:a.set(xlim=(25,475),ylim=(4,6.5),xticks=[25,100,200,300,400,475],xlabel='Axial position, z (mm)')
 else:a.set(xlim=(0,180),ylim=(0,20),xticks=np.arange(0,181,30),xlabel='Angle around cap (degrees)')
fig.legend(*a.get_legend_handles_labels(),ncol=4,loc='lower center',bbox_to_anchor=(.5,.106),frameon=False,fontsize=10.6)
fig.text(.075,.069,'Profiles use y = 0.2 mm and the finest tested mesh (1.2 mm on the floating electrode, 1.8 mm on the tube).',size=10,color=gray)
fig.text(.075,.047,'The tube geometry is an assumed perturbation. The peaks refer to the sampled paths. Raw field maxima are listed in three_summary.csv.',size=9.6,color=gray)
for ext,dpi in [('pdf',300),('svg',144),('png',108)]:fig.savefig(folder/('A_lead_profiles.'+ext),dpi=dpi,facecolor='white')
plt.close(fig)
