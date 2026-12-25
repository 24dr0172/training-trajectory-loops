"""Draw Figures 1, 2, 3 and A.1 (projections, intervals, threshold, octagon).

usage: python -B figures.py ARCHIVE residual_threshold.csv OUTDIR
"""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.spatial.distance import squareform
ROOT = Path(sys.argv[1]).resolve(); target = Path(sys.argv[3])
sys.path[:0] = [str(ROOT/'code')]
from metrics import DATA, rows
from resnet20 import pca
ink, teal, rust, grey = '#16354A', '#008066', '#A54322', '#475F70'
mpl.rcParams.update({'pdf.fonttype':42, 'ps.fonttype':42, 'font.family':'DejaVu Sans', 'font.size':9, 'text.color':ink,
                     'axes.labelcolor':ink, 'xtick.color':grey, 'ytick.color':grey, 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.edgecolor':'#ADBFC4', 'axes.linewidth':.7})
series = {(int(x['seed']),int(x['per_epoch']),x['plane']):x for x in rows(ROOT/'tables/resnet20.csv')}

def save(fig, name):
    fig.savefig(target/(name+'.pdf'), metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(target/(name+'.png'), dpi=200)
    plt.close(fig)

def percent(val,digits=2):
    return f"{float(val)*100:.{digits}f}"

def endpoints(ax,x):
    ax.scatter(*x[0],marker='o',facecolor='white',edgecolor=ink,lw=1.3,zorder=5,s=30)
    ax.scatter(*x[-1],marker='x',color=ink,lw=1.5,zorder=6,s=32)

def pca_figure():
    d=squareform(np.load(DATA/'resnet20/19001/distances.npy'))
    z,var=pca(d)
    z *= np.where(z[np.argmax(abs(z),axis=0),np.arange(3)]<0,-1,1)
    fig=plt.figure(figsize=(7.35,2.89))
    # Schematic oblique view. Height is compressed only for drawing.
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    turns,steps=3,480
    quarter=steps//4
    first_turn=slice(0,steps+1)
    ax=fig.add_axes([.005,.198,.286,.61])
    ax.set(aspect='equal',xlim=(-1.45,4),ylim=(-2.16,2.16))
    ax.set_axis_off()
    t=np.linspace(0,turns*2*np.pi,steps*turns+1)
    x,y=np.cos(t),np.sin(t)
    height=.43*y+3.06*(t/t[-1]-.5)+.39
    shadow=-1.62+.43*y
    for k in (0,quarter,2*quarter):
        ax.plot([x[k]]*2,[shadow[k],height[(turns-1)*steps+k]],ls='--',lw=.65,color='#A1B3BE')
    ax.plot(x[first_turn],shadow[first_turn],color=rust,lw=1.15)
    # Shade the rear half of each turn and draw the nearer arc over it.
    shade=LinearSegmentedColormap.from_list('helix',[ink,ink,'#638EA1','#83A5B5'])
    xy=np.column_stack((x,height))
    for i in range(0,len(t)-1,quarter):
        arc=xy[i:i+quarter+1]
        ax.plot(*arc.T,color='white',lw=3.5,zorder=2+i,solid_capstyle='butt')
        lines=np.stack([arc[:-1],arc[1:]],axis=1)
        ax.add_collection(LineCollection(lines,color=shade(.5+.5*y[i:i+quarter]),
                                         lw=1.9,capstyle='round',zorder=3+i))
    ax.scatter(*xy[0],marker='o',facecolor='white',edgecolor=ink,lw=1.3,zorder=len(t)+1,s=30)
    ax.scatter(*xy[-1],marker='x',color=ink,lw=1.5,zorder=len(t)+2,s=32)
    ax.plot(2.65+x[first_turn],y[first_turn],color=rust,lw=1.7)
    ax.scatter(3.65,0,s=62,facecolor='white',edgecolor=ink,lw=1.1,zorder=5)
    ax.scatter(3.65,0,s=15,color=ink,marker='x',lw=1.1,zorder=6)
    fig.text(.148,.929,'A   Three turns of a helix',weight='bold',fontsize=10,ha='center')
    fig.text(.080,.842,'3D sketch',ha='center',fontsize=8.8)
    fig.text(.217,.842,'Top view',ha='center',fontsize=8.8)
    fig.text(.148,.018,'Relative drawdown\n3D: 0%     Top view: 100%',
             ha='center',fontsize=8.8,weight='bold')

    for j,key in enumerate(('PC1-PC2','PC2-PC3')):
        x=z[:,j:j+2]
        a=series[19001,10,key]
        assert np.isclose(var[j:j+2].sum(),float(a['variance']))
        col=(teal,rust)[j]
        left=.367+.348*j
        ax=fig.add_axes([left,.36,.274,.393])
        ax.set_aspect('equal',adjustable='box')
        ax.plot(*x.T,color=col,lw=1.05)
        endpoints(ax,x)
        ax.margins(.11)
        for axis in (ax.xaxis,ax.yaxis): axis.set_major_locator(MaxNLocator(4))
        ax.tick_params(length=2,labelsize=8.4,pad=1.3)
        ax.set_xlabel(f'PC{1+j}',labelpad=1,fontsize=8.8)
        ax.set_ylabel(f'PC{2+j}',labelpad=1,fontsize=8.8)
        center=.469+.348*j
        fig.text(center,.929,('B   PC1–PC2 plane','C   PC2–PC3 plane')[j],
                 weight='bold',color=col,fontsize=10,ha='center')
        fig.text(center,.842,percent(a['variance'])+'% of variance  /  '+('no loop','one loop')[j],ha='center',fontsize=8.7)
        details=('Guaranteed by a loop  '+percent(a['plot_bound'])+'%\nLargest in the plot  '+percent(a['plot_best'],3 if j==0 else 2)+'%\nLargest in weight space  '+percent(a['full_best'],3)+'%')
        fig.text(center,.012,'Relative drawdown\n'+details,ha='center',fontsize=8.1,weight='bold',color=col)
    save(fig,'projections')

def octagon_figure():
    fig,axes=plt.subplots(1,3,figsize=(6.35,1.78))
    t=np.pi*np.arange(8)/4
    x,y=np.cos(t),np.sin(t)
    for ax,h,title in zip(axes,[1,2,4],['Scale 1','Scale √2','Scale 1.5']):
        ax.set(aspect='equal',xlim=(-1.16,1.16),ylim=(-1.16,1.16))
        ax.set_axis_off()
        ax.set_title(title,fontsize=9,pad=1)
        for i in range(8):
            if h==2:
                ix=[i,(i+1)%8,(i+2)%8]
                ax.fill(x[ix],y[ix],color='#d6efeb')
            if h==4: ax.fill(x,y,color='#e5edef')
        for i in range(8):
            for j in range(i):
                d=min(i-j,8-i+j)
                if d<=h: ax.plot(x[[i,j]],y[[i,j]],color=teal if d==1 else rust if d==2 else grey,lw=1.4 if d==1 else .8)
        ax.scatter(x,y,s=12,c=ink,zorder=4)
    fig.subplots_adjust(.02,.015,.98,.84,wspace=.05)
    save(fig,'octagon')

def segment_figure():
    from scipy.spatial.distance import squareform
    d = squareform(np.load(DATA/'dense/smallcnn_cifar10__sgd__seed171301.npy'))[1:,1:]
    r, = [x for x in csv.DictReader(open(sys.argv[2])) if (x['setting'],x['run'],x['plane']) == ('CNN dense','171301','PC2-PC3')]
    i, z = 169, pca(d)[0]
    plot, full = np.linalg.norm(z[i:,1:3]-z[i,1:3], axis=1), d[i,i:]
    assert r['pairs'] == '1' and plot[-1] <= float(r['birth'])*(1+1e-9) and plot.max() >= float(r['death'])*(1-1e-9)
    assert full.max() == full[-1]
    fig, ax = plt.subplots(figsize=(5.6,1.9)); fig.subplots_adjust(.108,.255,.955,.83)
    ax.set_axisbelow(True); ax.grid(axis='y', color='#dbe3e5', lw=.6); ax.tick_params(length=2.5, pad=3)
    for v, c, style, label in [(plot,rust,'-','PC2–PC3'),(full,teal,'--','Weight space')]:
        ax.plot(np.arange(i+1,2001), v/v.max(), color=c, lw=1.5, ls=style, label=label)
        ax.plot(2000, v[-1]/v.max(), 'o', color=c, ms=4, clip_on=False)
    ax.set(xticks=[i+1,500,1000,1500,2000], yticks=[0,.5,1], ylim=(-.035,1.055), xlim=(i+1,2000))
    ax.set_xlabel('Checkpoint', labelpad=1); ax.set_ylabel('Distance / own peak', fontsize=8.6)
    fig.legend(ncol=2, loc='upper center', frameon=False, bbox_to_anchor=(.54,1.032))
    save(fig, 'intervals')

def threshold_figure():
    data = [r for r in csv.DictReader(open(sys.argv[2])) if int(r['bars'])]
    def pick(plane, *settings):
        return [r for r in data if r['plane'] == plane and r['setting'] in settings]
    epochs = ('single epoch, first five', 'single epoch, second five')
    groups = [('Single epochs, PC1–PC2', pick('PC1-PC2', *epochs), teal, 'o', 15, .55, 341),
              ('Single epochs, PC2–PC3', pick('PC2-PC3', *epochs), rust, 'o', 15, .55, 205),
              ('Epoch ends, PC1–PC2', pick('PC1-PC2', 'epoch ends', 'constant 0.99'), teal, 's', 30, 1, 10),
              ('Epoch ends, PC2–PC3', pick('PC2-PC3', 'epoch ends'), rust, 's', 30, 1, 41),
              ('Adversarial game, PC1–PC2', pick('PC1-PC2', 'game'), teal, 'D', 44, 1, 5)]
    fig, ax = plt.subplots(figsize=(7.35, 3.25))
    fig.subplots_adjust(.083, .155, .985, .84)
    ax.set_axisbelow(True); ax.grid(axis='y', color='#dbe3e5', lw=.6)
    ax.axvspan(.02, 1, color='#e4f0ee', lw=0, zorder=0)
    ax.axvline(1, color=ink, lw=1.1, zorder=2)
    for label, g, c, m, s, a, n in groups:
        assert len(g) == n, (label, len(g))
        ax.scatter([float(r['ratio']) for r in g], [100*float(r['q_max']) for r in g], marker=m, s=s, color=c,
                   alpha=a, edgecolors='white', linewidths=.4, zorder=3 if m == 'o' else 5, clip_on=False, label=label)
    ax.set(xscale='log', xlim=(.02, 2600), ylim=(0, 100), yticks=[0,25,50,75,100],
           xlabel='Smallest residual distance ε divided by √(d² − b²)', ylabel='Largest drawdown of the weights (%)')
    ax.set_xticks([.1,1,10,100,1000], ['0.1','1','10','100','1000']); ax.minorticks_off(); ax.tick_params(length=2.5, pad=3)
    ax.text(.87, 4, 'Return guaranteed', ha='right', va='bottom', fontsize=8.8)
    ax.text(1.18, 97, 'No guarantee from b, d and ε', ha='left', va='top', fontsize=8.8)
    h, l = ax.get_legend_handles_labels(); order = [4, 0, 1, 2, 3]
    leg = fig.legend([h[i] for i in order], [l[i] for i in order], ncol=3, loc='upper center', frameon=False,
                     bbox_to_anchor=(.53, 1.005), fontsize=8.8, handletextpad=.3, columnspacing=1.6)
    for x in leg.legend_handles: x.set_alpha(1)
    save(fig, 'threshold')

if __name__ == '__main__':
    pca_figure(); segment_figure(); threshold_figure(); octagon_figure()
