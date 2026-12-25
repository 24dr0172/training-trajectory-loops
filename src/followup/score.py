"""Score the prespecified outcomes on archived arrays. No training or device required."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.spatial.distance import pdist,squareform
from scipy.sparse.csgraph import connected_components
from scipy.special import softmax
import gudhi

EPS=1e-6
def bars(d):
    st=gudhi.RipsComplex(distance_matrix=d).create_simplex_tree(max_dimension=2)
    st.compute_persistence(homology_coeff_field=2)
    return st.persistence_intervals_in_dimension(1).reshape(-1,2)
def scan(d):
    a=np.maximum.accumulate(np.triu(d),axis=1)
    r=np.full_like(d,-np.inf)
    ok=np.triu(a>0,1)
    r[ok]=1-d[ok]/a[ok]
    assert ok.any()
    ij=np.unravel_index(r.argmax(),r.shape)
    return a,r,ij
def writefile(path,rows):
    if not rows:return
    temp=path.with_suffix('.partial')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    temp.replace(path)
def analyse(d,steps,tag,logits=None):
    steps=np.asarray(steps)
    g=-.5*d**2;g=g-g.mean(0)-g.mean(1)[:,None]+g.mean()
    e,u=np.linalg.eigh(g)
    assert e[-1]>0
    p=squareform(pdist(u[:,-2:]*np.sqrt(np.maximum(e[-2:],0))))
    a,w,iw=scan(d);c,v,iv=scan(p)
    full,view=bars(d),bars(p)
    b,t=max(view,key=lambda z:(1-z[0]/z[1],-z[0]),default=(0.,0.))
    B=1-b/t if t else 0.
    G,H=B-w.max(),v.max()-w.max()
    assert G<=H+1e-10
    assert np.isfinite(v[iw]) and np.isfinite(w[iv])
    r=dict(**tag,states=len(d),weight_bars=len(full),plot_bars=len(view),
           weight_B=max((1-i/j for i,j in full),default=0.),B=B,birth=b,death=t,variance=e[-2:].sum()/e.sum(),
           weight_diameter=d.max(),projected_diameter=p.max(),relative_death=t/p.max() if t else '',
           weight_best=w.max(),view_best=v.max(),G=G,H=H,flag=int(G>EPS),large=int(G>EPS and w.max()<=EPS and v.max()>=.64),
           w_start=steps[iw[0]],w_end=steps[iw[1]],p_start=steps[iv[0]],p_end=steps[iv[1]],
           p_at_weight=v[iw],w_at_view=w[iv],pairs=0,minimum='',M='',shortfall='',missed_both='',component_shortfall='')
    pairs=[]
    if t:
        i,k=np.where(np.triu((p<=b)&(c>=t),1))
        assert len(i) and v[i,k].min()>=B-1e-10
        m=w[i,k].max()
        fail=B-m>EPS
        r.update(pairs=len(i),minimum=w[i,k].min(),M=m,shortfall=int(fail),missed_both=int(fail and G<=EPS and H<=EPS))
        assert G<=EPS or fail
        ii,jj=np.where(np.triu(p==b,1))
        if len(ii)==1:
            lab=connected_components(p<=b,directed=False)[1]
            member=lab[i]==lab[ii[0]]
            if member.any(): r['component_shortfall']=int(B-w[i[member],k[member]].max()>EPS)
        if logits is not None:
            x=softmax(logits.astype(float),axis=-1).reshape(len(d),-1)
        for l,h in zip(i,k,strict=True):
            z=dict(**tag,start=steps[l],end=steps[h],B=B,view=v[l,h],weight=w[l,h],
                   view_peak=c[l,h],view_end=p[l,h],weight_peak=a[l,h],weight_end=d[l,h],panel='')
            if logits is not None:
                q=np.linalg.norm(x[l:h+1]-x[l],axis=1)/np.sqrt(2000)
                if q.max()>0:z['panel']=1-q[-1]/q.max()
            pairs.append(z)
    diagram=[dict(**tag,space=space,birth=l,death=h) for space,data in (('weights',full),('plot',view)) for l,h in data]
    return r,pairs,diagram
def controls():
    theta=np.arange(8)*np.pi/4
    flat=np.c_[np.cos(theta),np.sin(theta)]
    lifted=np.c_[flat,[1.7,0,0,0,0,0,0,-1.7]]
    centre=lifted-lifted.mean(0)
    u,s,_=np.linalg.svd(centre,full_matrices=False)
    xy=u[:,:2]*s[:2]
    for x,expected in [(lifted,(0,1,1)),(xy,(1,1,0)),(np.c_[np.arange(4),np.zeros(4)],(0,0,0))]:
        r=analyse(squareform(pdist(x)),np.arange(len(x)),{})[0]
        assert (r['weight_bars'],r['plot_bars'],r['flag'])==expected
        if expected[1]:np.testing.assert_allclose(r['B'],.252163374085,atol=1e-10)
        else:assert r['shortfall']==''
def score(folder):
    start=json.loads((folder/'start.json').read_text())
    epoch_log=json.loads((folder/'epochs.json').read_text())
    arm=start['arm']
    results=[];pairs=[];diagrams=[]
    def add(d,steps,epoch,label,z):
        r,ps,bs=analyse(d,steps,dict(arm=arm,seed=start['seed'],epoch=epoch,variant=label),z)
        results.append(r);pairs.extend(ps);diagrams.extend(bs)
    if arm=='plain':
        for epoch in list(range(55,76))+list(range(91,111)):
            path=folder/f'epoch{epoch:03d}.npz'
            if not path.exists() or epoch>len(epoch_log):continue
            with np.load(path) as f:
                d=f['distances'];z=f['logits']
                np.testing.assert_array_equal(f['steps'],np.arange(99))
            for label,idx in [('full',np.arange(99)),('omit_first',np.arange(1,99)),
                              ('omit_last',np.arange(98)),('omit_both',np.arange(1,98)),
                              ('scheduled',np.array([0,*start['saves']]))]:
                add(d[np.ix_(idx,idx)],idx,epoch,label,z[idx] if label=='full' else None)
    elif len(epoch_log)==200:
        w=[];z=[]
        for epoch in range(1,201):
            with np.load(folder/f'epoch{epoch:03d}.npz') as f:
                w.append(f['weights'][-1]);z.append(f['logits'][-1])
        d=squareform(pdist(np.stack(w).astype(float)))
        np.save(folder/'distances.npy',d)
        add(d,np.arange(1,201),200,'ends',np.stack(z))
    for name,records in [('results',results),('pairs',pairs),('diagrams',diagrams)]:
        writefile(folder/(name+'.csv'),records)
    primary=[r for r in results if r['variant'] in ('full','ends')]
    if (folder/'trained.json').exists(): assert len(primary)==(41 if arm=='plain' else 1)
    return dict(observed=len(primary),with_bar=sum(r['plot_bars']>0 for r in primary),
                shortfalls=sum(int(r['shortfall'] or 0) for r in primary),
                missed_both=sum(int(r['missed_both'] or 0) for r in primary),
                **({k:float(primary[0][k]) for k in ('G','H','flag','large')} if arm!='plain' and primary else {}))
if __name__=='__main__':
    controls()
    print('Both matched octagons and the empty case passed.')
