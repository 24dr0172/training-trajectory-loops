"""Render Figure 1 and the eight-point construction in Figure A.1."""
from metrics import rows, DATA, OUT, dist

from resnet20 import pca
from scipy.spatial.distance import squareform
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
mpl.rcParams.update({'pdf.fonttype':42, 'ps.fonttype':42, 'font.family':'DejaVu Sans'})
def vector(fig,name):
    fig.savefig(target/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None})

from matplotlib.ticker import MaxNLocator

target = OUT / "plots"
target.mkdir(parents=True, exist_ok=True)
ink, teal, rust, grey = '#16354A', '#006D70', '#A54322', '#475F70'
mpl.rcParams.update({'font.size':9, 'savefig.dpi':1200, 'text.color':ink,
                     'axes.labelcolor':ink, 'xtick.color':grey, 'ytick.color':grey,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.edgecolor':'#ADBFC4','axes.linewidth':.7})
studies = rows(OUT/'resnet20.csv')
series = {(int(x['seed']),int(x['per_epoch']),x['plane']):x for x in studies}
assert len(series)==24 and all(x['full_bars']=='0' for x in studies)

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
        fig.text(center,.842,percent(a['variance'])+'% of variance  /  '+('no bar','one bar')[j],ha='center',fontsize=8.7)
        details=('Projected lower bound  '+percent(a['plot_bound'])+'%\nProjected maximum  '+percent(a['plot_best'],3 if j==0 else 2)+'%\nMaximum in weight space  '+percent(a['full_best'],3)+'%')
        fig.text(center,.012,'Relative drawdown\n'+details,ha='center',fontsize=8.1,weight='bold',color=col)
    fig.savefig(target/'projections.png')
    vector(fig,"projections")
    plt.close(fig)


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
    fig.savefig(target/'octagon.png')
    vector(fig,"octagon")
    plt.close(fig)

if __name__ == '__main__':
    octagon_figure()

    pca_figure()

    print('Plots written to',target)
