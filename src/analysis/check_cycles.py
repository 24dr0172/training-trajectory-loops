"""Independent F2 reduction for the two representative cycles in the README sensitivity analysis."""
from recalculate import np,pd,OUT,ROOT,E,P12,FIRST,PLAIN,data,coord,pdist,squareform
q=pd.read_csv(OUT/'qualifying_segments.csv.gz',float_precision='round_trip',dtype={'run':str})
q=q[(q.plane==P12)&q.epoch.notna()]
cases={(s,int(t)):v for (s,t),v in q.groupby(['run','epoch'])}
rows=[]
for group,s,t,rate,D in data():
    if group=='game': break
    if group not in [FIRST,PLAIN]: continue
    if (s,t) not in cases: continue
    f=cases[s,t]
    b,d=f.birth.iloc[0],f.death.iloc[0]
    P=squareform(pdist(coord(D)[0][:,:2]))
    edges=sorted((P[i,j],i,j) for i,j in zip(*np.nonzero(np.triu(P<=d,1))))
    lookup={(u,v):i for i,(_,u,v) in enumerate(edges)}
    # Generate each triangle from its two smallest vertices, then sort by its
    # final edge and by the vertex left out of that edge.
    tri=[]
    for ij,(_,i,j) in enumerate(edges):
        for k in range(j+1,len(P)):
            if (j,k) not in lookup or (i,k) not in lookup: continue
            e=(ij,lookup[j,k],lookup[i,k]); h=max(e)
            tri.append((h,i+j+k-edges[h][1]-edges[h][2],e))
    target=next(n for n,(x,i,j) in enumerate(edges) if x==b)
    outcome={(int(i),int(k)):int(y>=f.B.iloc[0]-E) for i,k,y in zip(f.start,f.end,f.R)}
    row=dict(seed=int(s),epoch=t)
    for label,sign in [('forward',1),('reverse',-1)]:
        basis={}
        for last,third,ids in sorted(tri,key=lambda z:(z[0],sign*z[1])):
            col=set(ids)
            while col and max(col) in basis: col.symmetric_difference_update(basis[max(col)])
            if not col: continue
            low=max(col)
            basis[low]=col
            if low==target:
                assert edges[last][0]==d
                support={tuple(edges[x][1:]) for x in col}
                deg=np.bincount(np.array(list(support)).ravel())
                assert (deg%2==0).all()
                allowed=support.intersection(outcome)
                assert allowed
                row[label+'_qualifying']=len(allowed)
                row[label+'_reached']=max(outcome[e] for e in allowed)
                break
        else: raise AssertionError((s,t))
    rows.append(row)
a=pd.DataFrame(rows)
r=pd.concat([pd.read_csv(ROOT/'momentum/expected'/f'{v}.csv') for v in ('original','plain')])
j=a.merge(r[r.bar==1],on=['seed','epoch'],validate='one_to_one')
assert len(a)==len(j)==341
assert (j.forward_reached==1-j.cycle).all() and (j.reverse_reached==1-j.reverse).all()
a.to_csv(OUT/'cycle_recheck.csv',index=False)
print('Representative counts checked by set reduction:',len(a),a.forward_reached.sum(),a.reverse_reached.sum(),'epochs with a changed verdict:',(a.forward_reached!=a.reverse_reached).sum())
