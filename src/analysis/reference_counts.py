"""Count random segments at each length and check the expectations for the length-matched comparison."""
from recalculate import data, OUT, E, pd, np, math, P12, P23, Counter
p=pd.read_csv(OUT/'plots.csv',dtype={'run':str},float_precision='round_trip')
q=pd.read_csv(OUT/'qualifying_segments.csv.gz',dtype={'run':str},float_precision='round_trip')
keys=['setting','run','epoch','plane']
q={k:v for k,v in q[q.epoch.notna()].groupby(keys)}
p=p[p.epoch.notna() & (p.bars>0)].set_index(keys)
rows=[]
for group,s,t,rate,D in data():
    if group=='game': break
    n=len(D)
    for label in (P12,P23):
        k=(group,s,t,label)
        if k not in q:continue
        z=q[k]
        rec=p.loc[k]
        miss=np.ones(4)
        for length,m in sorted(Counter(z.length).items()):
            N=n-length
            rs=np.array([1-D[i,i+length]/D[i,i:i+length+1].max() for i in range(N)])
            K=int((rs>E).sum()); T=int((rs>=rec.bound-E).sum())
            factors=[math.comb(N-K,m)/math.comb(N,m),(1-K/N)**m,
                     math.comb(N-T,m)/math.comb(N,m),(1-T/N)**m]
            miss*=factors
            rows.append([*k,rec.bound,length,m,N,K,T,*factors])
        np.testing.assert_allclose(1-miss,rec[['ref_R','ref_R_wr','ref_B','ref_B_wr']].astype(float).to_numpy(),atol=1e-11,rtol=0)
assert len(q)==len(p)==956
v=pd.DataFrame(rows,columns=[*keys,'B','length','draws','possible','returns','attainments',
                        'miss_R','miss_R_wr','miss_B','miss_B_wr'])
v.to_csv(OUT/'reference_by_length.csv.gz',index=False)
print('Both reference calculations verified for',len(p),'loop-bearing windows and',len(v),'window-length groups.')
