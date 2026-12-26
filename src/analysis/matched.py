"""Typeset the archive summaries and plot stored values. No training or fitting."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullLocator

out = Path(sys.argv[1])
src = Path(sys.argv[2])
tables = out/'tables'
figures = out/'figures'
tables.mkdir(parents=True, exist_ok=True)
figures.mkdir(parents=True, exist_ok=True)
data = pd.read_csv(src/'plots.csv')
rows = pd.read_csv(src/'settings.csv')
epochs = pd.read_csv(src/'matched_epochs.csv')
illustration = pd.read_csv(src/'illustration.csv')
assert len(epochs)==205 and len(rows)==9

def line(items):
    return ' & '.join(map(str,items)) + ' \\\\'+'\n'

def table():
    # Each outcome in Table 1 counts an epoch at most once.
    body=''
    for arm,label in [('plain','Plain SGD'),('momentum','SGD with momentum 0.90')]:
        assert epochs['bars_'+arm].gt(0).all()
        body+=line([label]+[int(epochs[k+'_'+arm].sum()) for k in ('certified','peak','actual','reached')])
    (tables/'matched_returns.tex').write_text(body)
    shared=pd.read_csv(src/'both_planes.csv').set_index('group').loc['pooled plain']
    body=''
    for suffix,label in [('12','PC1--PC2'),('23','PC2--PC3')]:
        counts=[int(shared[k+suffix]) for k in ('reach','outside','impossible')]
        assert sum(counts)==shared.shared
        body+=line([label]+counts)
    (tables/'planes.tex').write_text(body)
    # Compute the expected count by summing the per-epoch probabilities.
    body=''
    for name,frame in [('55--75',epochs[epochs.epoch.between(55,75)]),
                       ('91--110',epochs[epochs.epoch.between(91,110)]),
                       ('Pooled',epochs)]:
        assert frame.actual_plain.all() and not frame.actual_momentum.any()
        body+=line([name,len(frame),f'{100*frame.bound_plain.median():.2f}',
                    int(frame.pairs_plain.median()),int(frame.reached_plain.sum()),
                    f'{frame.ref_B_plain.sum():.3f}',f'{100*frame.bound_momentum.median():.2f}',
                    int(frame.pairs_momentum.median()),int(frame.reached_momentum.sum())])
    (tables/'periods.tex').write_text(body)
    body=''
    for seed,frame in epochs.groupby('run'):
        early=frame[frame.epoch.between(55,75)]
        late=frame[frame.epoch.between(91,110)]
        assert len(early)==21 and len(late)==20
        body+=line([int(seed),int(frame.peak_plain.sum()),int(early.reached_plain.sum()),
                    int(late.reached_plain.sum()),int(frame.reached_plain.sum()),
                    f'{100*(frame.reached_plain.mean()-frame.ref_B_plain.mean()):.2f}',
                    f'{100*frame.bound_plain.median():.2f}',f'{100*frame.bound_momentum.median():.2f}'])
    (tables/'seeds.tex').write_text(body)
    body=''
    for j,label in [(7,'Matched, plain'),(8,'Matched, 0.90'),(2,'First five, plain'),(1,'All ten, plain'),
                    (6,'Matched, 0.90'),(3,'Epoch ends'),(4,'Epoch ends'),(5,'Extra runs, 0.99'),(0,'Game')]:
        a=rows.iloc[j]
        if j in (1,3,0): body+=r'\addlinespace[3pt]'+'\n'
        def interval(l,h):
            if l==h==0: return '0'
            return f'{l:.2f}--{h:.2f}'
        if a.loops:
            w=interval(a.weight_max_Q_min_pct,a.weight_max_Q_max_pct)
            if 0<a.weight_max_Q_max_pct<.01: w=f'0--{a.weight_max_Q_max_pct:.4f}'
            cells=[interval(a.rho_min,a.rho_max),w,int(a.guaranteed_C),int(a.positive_P),int(a.actual_R),int(a.reached_B)]
        else: cells=['---']*6
        body+=line([label,a.plane.replace('-','--'),f'{a.loops}/{a.plots}']+cells)
    (tables/'settings.tex').write_text(body)

ink='#182e40'
navy='#324f79'
teal='#007269'
orange='#bb471a'
violet='#763f91'
gray='#596877'
grid='#d7e0e4'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.6,'text.color':ink,'axes.labelcolor':ink,
'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#93a7b1','pdf.fonttype':42,
'xtick.color':gray,'ytick.color':gray,'axes.titleweight':'bold','axes.titlecolor':ink,
'xtick.labelsize':8.4,'ytick.labelsize':8.4,'axes.titlesize':10.3,'axes.labelsize':9.4,
'xtick.major.size':3,'ytick.major.size':3,'axes.linewidth':0.75})
def save(fig,name):
    fig.savefig(figures/(name+'.pdf'),bbox_inches='tight',pad_inches=.035,
                metadata={'CreationDate':None,'ModDate':None,'Creator':'Matplotlib'})
    fig.savefig(figures/(name+'.png'),dpi=200,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)

def threshold():
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.16),sharey=True)
    fig.subplots_adjust(wspace=.115,bottom=.21,top=.78,left=.1,right=.988)
    for j,(ax,plane) in enumerate(zip(axes,['PC1-PC2','PC2-PC3'])):
        v=data[(data.plane==plane)&(data.bars>0)]
        count=0
        ax.set_xscale('log')
        ax.set_ylim(-5,104)
        ax.set_yticks([0,25,50,75,100])
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=grid,lw=.55)
        ax.set_xlim((.02,3200) if not j else (.55,40))
        ticks=[.1,1,10,100,1000] if not j else [1,2,5,10,20]
        ax.set_xticks(ticks,labels=[str(t) for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.axvspan(ax.get_xlim()[0],1,color='#edf6f4',zorder=-1)
        ax.axvline(1,color=ink,lw=1,ls='--',zorder=1)
        ax.set_title(('A   PC1–PC2' if j==0 else 'B   PC2–PC3'),loc='left',pad=26)
        if not j: ax.set_ylabel('Largest weight drawdown (%)')
        groups=[('First five','single epoch, first five',navy,'o'),('Matched plain','single epoch, second five',teal,'^')]
        if j==0: groups.extend([('Game','game',violet,'D'),('Epoch ends',['epoch ends','constant 0.99'],ink,'x')])
        else: groups.extend([('Momentum','single epoch, momentum 0.90',orange,'s'),('Epoch ends','epoch ends',ink,'x')])
        for lg,g,col,mark in groups:
            m=v[v.setting.isin(g if isinstance(g,list) else [g])]
            count+=len(m)
            # Stabilize PDF coordinates across BLAS implementations at subpixel precision.
            ax.scatter(m.ratio.round(7),m.q_max*100,s=14 if mark in ('^','o') else 23,marker=mark,
                       color=col,linewidths=.8 if mark=='x' else 0,alpha=.62 if mark in ('^','o') else .92,label=lg)
        assert count==[356,656][j]
        ax.legend(loc='lower left',bbox_to_anchor=(-.027,1.014),fontsize=7.8,frameon=False,
                  handletextpad=.18,handlelength=1,columnspacing=.78,ncol=4,borderaxespad=0)
    fig.text(.54,.045,'Minimum residual distance / threshold  (log scale)',ha='center',fontsize=9.5)
    save(fig,'threshold')

def matched():
    fig=plt.figure(figsize=(8.0,4.95))
    for j,(suffix,col,title) in enumerate([('second five',teal,'Plain SGD'),('momentum 0.90',orange,'SGD with momentum 0.90')]):
        a=illustration[illustration.arm.str.endswith(suffix)].sort_values('step').reset_index(drop=True)
        r=a.iloc[0]; i=int(r.start); k=int(r.end)
        sel=a.iloc[i:k+1]
        assert len(a)==99 and r.seed==221401 and r.epoch==100
        left=.101+.49*j
        ax=fig.add_axes([left,.572,.375,.345])
        ax.plot(a.pc2,a.pc3,color='#bdcbd3',lw=1.8)
        ax.plot(sel.pc2,sel.pc3,color=col,marker='.',ms=3.2,lw=1.5)
        ax.scatter(a.pc2[i],a.pc3[i],facecolors='white',edgecolors=ink,marker='o',s=46,lw=1.5,zorder=5)
        ax.scatter(a.pc2[k],a.pc3[k],c=ink,marker='x',s=46,lw=1.7,zorder=6)
        ax.set_aspect('equal',adjustable='datalim')
        ax.set_xlabel('PC2',labelpad=1)
        ax.set_ylabel('PC3',labelpad=2)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.margins(.07)
        ax.set_title('AB'[j]+'   '+title,loc='left',pad=7)
        bx=fig.add_axes([left,.097,.375,.254])
        bx.set_axisbelow(True);bx.grid(axis='y',color=grid,lw=.65)
        for key,c,ls,lab in [('weight_distance',col,'-','Weights'),('plot_distance',gray,'--','Plot')]:
            bx.plot(sel.step,sel[key]/sel[key].max(),color=c,ls=ls,lw=1.75,label=lab)
        bx.set_ylim(-.03,1.05);bx.set_xlim(i,k);bx.set_yticks([0,.5,1])
        bx.set_xticks([i,30,45,60,k])
        bx.set_ylabel('Distance / peak',labelpad=2);bx.set_xlabel('Update',labelpad=1)
        bx.set_title('CD'[j]+f'   Weight drawdown  {100*r.R:.2f}%',loc='left',fontsize=9.7,pad=6)
        bx.legend(loc='upper left',bbox_to_anchor=(.0,1.015),frameon=False,fontsize=7.7,handlelength=1.5,borderpad=.22,labelspacing=.18)
    save(fig,'matched')
if __name__=='__main__':
    table()
    threshold()
    matched()
