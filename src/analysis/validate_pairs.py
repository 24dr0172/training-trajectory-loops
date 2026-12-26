"""Check the 925-plot audit population and the variance rule on fixed qualifying sets.
Usage: python validate_pairs.py EXTRACTED_RELEASE [results]
"""
import recalculate as core
from recalculate import np, pd, OUT, ROOT, E, P12, P23, FIRST, PLAIN, MOM, data, coord
from scipy.spatial.distance import pdist,squareform
from scipy.stats import hypergeom
from collections import Counter
from pathlib import Path
allq=pd.read_csv(OUT/'qualifying_segments.csv.gz',dtype={'run':str,'epoch':str,'rate':str},keep_default_na=False)
p=pd.read_csv(OUT/'plots.csv',dtype={'run':str,'epoch':str,'rate':str},keep_default_na=False)
outrows=[];adaptive=[];seen=0
# Pre-index by the original analysis keys
keys=['setting','run','epoch','plane','rate']
segments={k:z for k,z in allq.groupby(keys)}
ref=p.set_index(keys)
for group,run,e,rate,D in data():
    if group in ['epoch ends',FIRST]: planes=[P12,P23]
    elif group in [PLAIN,MOM,'game','constant 0.99']: planes=[P12]
    else: continue
    X,w=coord(D)
    for plane in planes:
        key=(group,run,str(e),plane,str(rate))
        seen+=1
        if key not in segments: assert ref.loc[key,'pairs']==0; continue
        z=segments[key]; I=z.start.to_numpy();J=z.end.to_numpy()
        R=z.R.to_numpy();C=z.C.to_numpy()
        if plane==P23: Xuse=X[:,[1,2,0,*range(3,len(D))]]
        else: Xuse=X
        # Test nested levels on the original candidates only. Add PC1 first for PC2-PC3.
        r=int((w>w[0]*1e-12).sum())
        ranks=sorted({m for m in [2,3,5,10,20,40,80,r] if m<=r})
        prev=C; gap=0.;checks=0
        for m in ranks:
            dist=squareform(pdist(Xuse[:,:m]))
            ix=np.array([i+dist[i,i:k+1].argmax() for i,k in zip(I,J)])
            bound=(1-D[I,J]/dist[I,ix]).clip(0.)
            witness=(1-D[I,J]/D[I,ix]).clip(0.)
            gap=max(gap,(prev-bound).max(),(bound-witness).max(),(witness-R).max())
            checks+=len(I)
            prev=bound
        err=np.max(abs(prev-R))
        assert gap<1e-8 and err<1e-7,(key,gap,err)
        outrows.append(dict(zip(keys,key),pairs=len(I),nested_tests=checks,rank=r,violation_max=gap,full_rank_error=err))
        # Additional diagnostic for PC1-PC2 with variance fitted within EACH window.
        if e!='' and plane==P12 and group in [FIRST,PLAIN]:
            m=int(np.searchsorted(np.cumsum(w),.95))+1
            dist=squareform(pdist(X[:,:m]))
            bound=np.array([max(0,1-D[i,k]/max(dist[i,i:k+1])) for i,k in zip(I,J)])
            good=R>E
            adaptive.append(dict(seed=run,epoch=e,components=m,variance=w[:m].sum(),positive=good.sum(),recovered=(good & (bound>=.9*R)).sum()))
            # Independent direct interval enumeration and hypergeometric comparisons
            current=ref.loc[key]
            for outcome,column in [('actual','ref_R'),('attain','ref_B')]:
                p0=1.
                for l,count in Counter(J-I).items():
                    all_r=[1-D[i,i+l]/max(D[i,i:i+l+1]) for i in range(len(D)-l)]
                    hits=sum(val>E if outcome=='actual' else val>=float(z.B.iloc[0])-E for val in all_r)
                    p0*=hypergeom.pmf(0,len(all_r),hits,count)
                assert abs(1-p0-float(current[column]))<1e-10
v=pd.DataFrame(outrows); v.to_csv(OUT/'pair_validation.csv',index=False)
a=pd.DataFrame(adaptive);a.to_csv(OUT/'first_95_variance.csv',index=False)
print('Archive subset plots, loop plots, pairs, nested tests:',seen,len(v),v.pairs.sum(),v.nested_tests.sum())
print('Worst positive order discrepancy and full reconstruction error:',v.violation_max.max(),v.full_rank_error.max())
print('First 95% variance: windows, min/median/max PCs, actual, hits',len(a),a.components.min(),a.components.median(),a.components.max(),a.positive.sum(),a.recovered.sum())
print('Length reference independently verified for',len(a),'epochs.')
assert seen==925 and len(a)==341
