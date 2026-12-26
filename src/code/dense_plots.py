"""Plot distance and sampling diagnostics for the first five plain SGD runs. Omit initialisation."""
from metrics import DATA,OUT,rows
from resnet20 import pca
import numpy as np
from scipy.spatial.distance import squareform
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'pdf.fonttype':42, 'ps.fonttype':42, 'font.family':'DejaVu Sans'})
def vector(fig,name):
    fig.savefig(target/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})

from matplotlib.lines import Line2D

target=OUT/'plots'
target.mkdir(parents=True,exist_ok=True)
ink,teal,rust,grey='#17364B','#00716D','#AB4525','#5D6970'
mpl.rcParams.update({'font.size':9.3,'savefig.dpi':480,'text.color':ink,
 'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,'axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#9DAFB5','axes.linewidth':.65})
def bars(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dbe3e5',lw=.6)
    ax.tick_params(length=2.5,pad=3)

runs=[r for r in rows(OUT/'cnn_planes.csv') if r['rate']=='10' and r['plane']=='PC23']
assert len(runs)==5
fig,ax=plt.subplots(figsize=(5.6,1.85))
fig.subplots_adjust(.108,.27,.955,.82)
r=next(r for r in runs if r['seed']=='171301')
d=squareform(np.load(DATA/'dense'/('smallcnn_cifar10__sgd__seed'+r['seed']+'.npy')))[1:,1:]
i=int(r['best_eligible_start'])-1
assert r['eligible']=='1' and r['best_eligible_end']=='2000'
z,_=pca(d)
proj=np.linalg.norm(z[i:,1:3]-z[i,1:3],axis=1)
full=d[i,i:]
assert np.isclose(proj[-1],float(r['lead_birth']),rtol=1e-6) or proj[-1]<float(r['lead_birth'])
assert np.isclose(proj.max(),float(r['lead_death']),rtol=1e-6) or proj.max()>float(r['lead_death'])
assert 100*(1-proj[-1]/proj.max())>=float(r['B_pct'])-1e-6 and full.max()==full[-1]
bars(ax)
for v,c,style in [(proj,rust,'-'),(full,teal,'--')]:
    ax.plot(np.arange(i+1,2001),v/v.max(),color=c,lw=1.3,ls=style)
    ax.plot(2000,v[-1]/v.max(),'o',color=c,ms=3.5,clip_on=False)
ax.set(xlabel='Checkpoint',ylabel='Distance / own peak',xticks=[i+1,500,1000,1500,2000],
       yticks=[0,.5,1],ylim=(-.035,1.055),xlim=(i+1,2000))
ax.set_xlabel('Checkpoint',labelpad=1)
ax.yaxis.label.set_fontsize(8.4)
fig.legend([Line2D([],[],color=rust),Line2D([],[],color=teal,ls='--')],
           ['PC2–PC3','Weight space'],ncol=2,loc='upper center',frameon=False,bbox_to_anchor=(.54,1.032))
fig.savefig(target/'intervals.png')
vector(fig,"intervals")
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7.35,2.30))
fig.subplots_adjust(.079,.251,.975,.84,wspace=.25)
data=rows(OUT/'scale_curve.csv')
for ax,k,t,c in zip(axs,('bound_pct','direct_max_pct'),('A    Bound by death cutoff','B    Maximum by peak cutoff'),(rust,teal)):
    values=[]
    for run in runs:
        subset=[x for x in data if x['run'].endswith('seed'+run['seed'])]
        xs=[float(x['share_of_diameter'])*100 for x in subset]
        np.testing.assert_allclose(xs,[0,.01,.03,.1,.3,1,3])
        values.append([float(x[k]) for x in subset])
    a=np.array(values)
    assert (a[:,-1]==0).all()
    bars(ax)
    ax.set_title(t,loc='left',weight='bold',fontsize=10,pad=6)
    ax.fill_between(range(7),a.min(0),a.max(0),color=c,alpha=.13,linewidth=0)
    ax.plot(range(7),a.T,color=c,alpha=.45,lw=.8)
    ax.plot(range(7),np.median(a,0),'o-',lw=1.8,ms=4,color=c)
    ax.set(xticks=range(7),xticklabels=['0','0.01','0.03','0.1','0.3','1','3'],ylim=(-1.1,34),
           yticks=[0,10,20,30],yticklabels=['0%','10%','20%','30%'])
fig.text(.53,.035,'Minimum death scale (A) or peak distance (B) as % of diameter in weight space',ha='center')
fig.savefig(target/'scale.png')
vector(fig,"scale")
plt.close(fig)
