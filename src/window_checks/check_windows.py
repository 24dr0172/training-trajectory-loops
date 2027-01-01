"""Exploratory geometric comparisons. Write only to work/window_checks/."""
import csv
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import gudhi
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components

def scan(d):
    peak=np.maximum.accumulate(np.triu(d),axis=1)
    return peak, np.triu(1-np.divide(d,peak,out=np.ones_like(d),where=peak>0),1)

def project(d):
    x=-0.5*d**2
    g=x-x.mean(axis=0)-x.mean(axis=1)[:,None]+x.mean()
    w,u=np.linalg.eigh(g)
    return squareform(pdist(u[:,-2:]*np.sqrt(w[-2:])))

def leading(p):
    st=gudhi.RipsComplex(distance_matrix=p).create_simplex_tree(max_dimension=2)
    st.compute_persistence(homology_coeff_field=2)
    bars=st.persistence_intervals_in_dimension(1)
    if not len(bars): return 0,0,0
    b,t=max(bars,key=lambda z:(1-z[0]/z[1],-z[0]))
    return b,t,1-b/t

def save(name,rows):
    out=Path(__file__).resolve().parents[1]/'work/window_checks'
    out.mkdir(parents=True,exist_ok=True)
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def representative(p,b,t,reverse=False):
    """Reduce triangle boundaries over F2. Edges ordered by (length,i,k).
    Process each triangle at its last edge, ties by third vertex. The reduced
    column pivoting at b is a cycle at birth and a boundary at t. It cannot
    bound earlier, as b is not a pivot of the earlier boundary subspace.
    """
    n=len(p)
    edges=sorted((p[i,k],i,k) for i,k in zip(*np.where(np.triu(p<=t,1))))
    seen=[set() for _ in range(n)]
    bits={}
    pivots={}
    for ix,(length,i,k) in enumerate(edges):
        bits[i,k]=bits[k,i]=1<<ix
        for j in sorted(seen[i]&seen[k],reverse=reverse):
            column=bits[i,k]^bits[i,j]^bits[j,k]
            while column:
                m=column.bit_length()-1
                if m not in pivots:
                    pivots[m]=column
                    if edges[m][0]==b:
                        assert length==t
                        support={(u,v) for a,(_,u,v) in enumerate(edges[:m+1]) if column>>a&1}
                        nodes=np.array(sorted({q for e in support for q in e}))
                        adjacency=np.zeros((n,n),dtype=int)
                        for u,v in support: adjacency[u,v]=adjacency[v,u]=1
                        assert np.all(adjacency.sum(1)%2==0)
                        return support,connected_components(adjacency[np.ix_(nodes,nodes)],directed=False)[0]
                    break
                column^=pivots[m]
        seen[i].add(k)
        seen[k].add(i)
    raise AssertionError("Birth not paired at the expected death")

def review(root):
    with (root/'tables/per_update.csv').open() as f:
        known={(int(r['seed']),int(r['epoch'])):r for r in csv.DictReader(f) if r['plane']=='PC12'}
    sets=defaultdict(set)
    with (root/'tables/update_pairs.csv').open() as f:
        for r in csv.DictReader(f):
            if r['plane']=='PC12':
                sets[int(r['seed']),int(r['epoch'])].add((int(r['start']),int(r['end'])))
    windows=[]; details=[]
    for seed in range(171301,171306):
        with np.load(root/f'data/windows/{seed}.npz') as f:
            epochs,mat=f['epochs'],f['distances']
        for epoch,triangle in zip(epochs,mat,strict=True):
            r=known[seed,epoch]
            d=squareform(triangle)
            p=project(d)
            _,W=scan(d)
            A,P=scan(p)
            b,t,B=leading(p)
            assert abs(100*B-float(r['B_pct']))<1e-7
            if not B:
                assert not sets[seed,epoch]
                continue
            I,K=np.where(np.triu((p<=b)&(A>=t),1))
            assert set(zip(I,K))==sets[seed,epoch]
            # A unique entering edge identifies the birth component. Connectivity is
            # necessary for membership in a connected representative, not sufficient.
            i0,k0=np.where(np.triu(p==b,1))
            assert len(i0)==1
            _,labels=connected_components(p<=b,directed=False)
            inside=labels[I]==labels[i0[0]]
            assert inside.any()
            M=W[I,K].max()
            assert abs(100*M-float(r['full_on_best_pct']))<1e-7
            fail=B-M>1e-6
            assert int(fail)==int(r['all_below'])
            u,v=np.unravel_index(np.argmax(P),P.shape)
            row=dict(seed=seed,epoch=epoch,B_pct=100*B,M_pct=100*M,shortfall=int(fail),
                     G_pp=100*(B-W.max()),H_pp=100*(P.max()-W.max()),pairs=len(I),
                     below=int((B-W[I,K]>1e-6).sum()),outside=int((~inside).sum()),
                     component_M_pct=100*W[I[inside],K[inside]].max(),
                     component_shortfall=int(B-W[I[inside],K[inside]].max()>1e-6),
                     scan_start=u,scan_end=v,scan_in_Q=int((u,v) in sets[seed,epoch]),
                     scan_projected_pct=100*P[u,v],scan_weight_pct=100*W[u,v],
                     scan_overstates=int(P[u,v]-W[u,v]>1e-6))
            cycle,parts=representative(p,b,t)
            alt,_=representative(p,b,t,True)
            on=np.array([(i,k) in cycle for i,k in zip(I,K)])
            other=np.array([(i,k) in alt for i,k in zip(I,K)])
            assert on.any() and other.any()
            assert np.all(inside[on]) and np.all(inside[other])
            alt_m=W[I[other],K[other]].max()
            row.update(reverse_cycle_M_pct=100*alt_m,reverse_cycle_shortfall=int(B-alt_m>1e-6),
                       reverse_edges=' '.join(f"{i}-{k}" for i,k in sorted(alt)))
            cycle_m=W[I[on],K[on]].max()
            row.update(cycle_parts=parts,cycle_pairs=int(on.sum()),cycle_M_pct=100*cycle_m,
                       cycle_shortfall=int(B-cycle_m>1e-6),same_reverse=int(alt==cycle),
                       cycle_edges=' '.join(f"{i}-{k}" for i,k in sorted(cycle)))
            for i,k,c in zip(I,K,inside,strict=True):
                q=dict(seed=seed,epoch=epoch,start=i,end=k,shortfall=int(fail),B_pct=100*B,
                       in_birth_component=int(c),on_cycle=int((i,k) in cycle),on_reverse=int((i,k) in alt),projection_pct=100*P[i,k],weight_pct=100*W[i,k])
                details.append(q)
            windows.append(row)
    assert len(known)==205 and len(windows)==175 and sum(r['shortfall'] for r in windows)==14
    save('window_audit.csv',windows)
    save('pair_audit.csv',details)
    print('Checked geometry of',len(windows),'PC1-PC2 windows with',len(details),'qualifying segments')
if __name__=='__main__':
    review(Path(__file__).resolve().parents[1])
