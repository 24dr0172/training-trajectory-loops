"""Read recalculate.py output and tabulate all archive checks. Use unrounded values for comparisons."""
import sys,os
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2] if len(sys.argv)>2 else "results").resolve()
def read(f):return pd.read_csv(out/f,dtype={'run':str,'rate':str},float_precision='round_trip')
def save(obj,key):
    df=obj if isinstance(obj,pd.DataFrame) else pd.DataFrame(obj)
    df.to_csv(out/f"{key}.csv",index=False)
    return df
P12,P23='PC1-PC2','PC2-PC3'
F,A,M='single epoch, unmatched plain','single epoch, matched plain','single epoch, momentum 0.90'
p=read('plots.csv'); q=read('qualifying_segments.csv.gz'); w=p[p.epoch.notna()].copy()
assert len(w)==1230 and w[p.columns[0]].notna().all()
tol=1e-6
def stats(f):
    x=f[f.bars>0]
    ret=dict(plots=len(f),loops=len(x),segments=x.pairs.sum(),candidates_median=x.pairs.median(),
        B_median=x.bound.median(),B_min=x.bound.min(),B_max=x.bound.max(),death_share_median=x.death_share.median(),
        min_rho=x.ratio.min(),rho_median=x.ratio.median(),max_rho=x.ratio.max(),Rmin=x.q_max.min(),
        Rmedian=x.q_max.median(),Rmax=x.q_max.max(),median_window_length=x.median_length.median(),
        n_anywhere=int(f.all_return.sum()),n_coincide=int(((x.peak==1)&(x.reached==1)).sum()))
    for c in ['step_case','certified','subthreshold','peak','actual','reached','all_reach','extra_peak',
              'mid_floor','mid_ceil','missed','observed_anywhere_B']:
        ret[c]=int(x[c].sum())
    if x.epoch.notna().all() and len(x):
        for c in ['ordinary_returns','total_intervals','ref_R','ref_B','ref_R_wr','ref_B_wr']:
            ret[c]=x[c].sum()
        ret['return_delta_pp']=100*(ret['actual']-ret['ref_R'])/len(x)
        ret['attainment_delta_pp']=100*(ret['reached']-ret['ref_B'])/len(x)
    return ret
def summary(frame,keys,name):
    data=[]
    for g,f in frame.groupby(keys,dropna=False,sort=False):
        if not isinstance(g,tuple): g=(g,)
        data.append({**dict(zip(keys,g)),**stats(f)})
    return save(data,name)
a=summary(p,['setting','plane','rate'],'by_setting')
s=summary(w,['setting','plane','run'],'by_seed')
base=w[(w.plane==P12)&(w.setting!=M)]
pool=summary(w[w.setting!=M],['plane'],'plain_pooled')
print('Plain SGD, both cohorts');print(pool.to_string(index=False))
for g in [A,M]:
    print(g,stats(w[(w.plane==P23)&(w.setting==g)]))
for plane in [P12,P23]:
    f=s[(s.plane==plane)&(s.setting!=M)]
    print(plane,'mean within-seed differences pp',f[['return_delta_pp','attainment_delta_pp']].mean().to_dict(),
          'positive seeds', (f[['return_delta_pp','attainment_delta_pp']]>0).sum().to_dict())
# Aggregate interval lengths and checks for theorem and peak on the same pairs.
def intervals(df):
    row=[]
    for key,z in df.groupby(['setting','plane','rate']):
        row.append(dict(setting=key[0],plane=key[1],rate=key[2],n=len(z),shortest=z.length.min(),
           median=z.length.median(),longest=z.length.max(),positive=(z.R>tol).sum(),reached=(z.R>=z.B-tol).sum(),
           positive_C=(z.C>tol).sum(),positive_P=(z.P>tol).sum(),min_C=z.C.min(),min_R=z.R.min(),max_R=z.R.max(),
           B_violations=int((z.B>z.plot_return+1e-9).sum()),C_violations=int((z.C>z.P+1e-9).sum()),
           P_violations=int((z.P>z.R+1e-9).sum())))
    return save(row,'segment_summary')
intervals(q)
print('All plots',len(p),'with bars',int((p.bars>0).sum()),'qualifying segments',int(p.pairs.sum()))
def paired(plane):
    z=w[w.plane==plane]
    g=z[z.setting==A].merge(z[z.setting==M],on=['run','epoch'],suffixes=('_plain','_momentum'),validate='one_to_one')
    assert len(g)==205
    return g
pa=paired(P23)
save(pa,'matched_epochs')
def diff(z):
    both=z[(z.bars_plain>0)&(z.bars_momentum>0)]
    x=both.actual_plain==1; y=both.actual_momentum==1
    assert (both.ratio_plain>=1).all() and (both.ratio_momentum>=1).all()
    return dict(epochs=len(z),both_loop=len(both),both_return=int((x&y).sum()),
           plain_only=int((x&~y).sum()),momentum_only=int((~x&y).sum()),neither=int((~x&~y).sum()),
           paired_diff=(x.astype(float)-y.astype(float)).mean(),
           baseline_diff=(both.ref_R_plain-both.ref_R_momentum).mean(),
           B_plain=both.bound_plain.median(),B_momentum=both.bound_momentum.median(),
           peak_plain=int(both.peak_plain.sum()),reach_plain=int(both.reached_plain.sum()),
           return_anywhere_plain=int(z.all_return_plain.sum()),return_anywhere_momentum=int(z.all_return_momentum.sum()))
print(save([dict(seed=seed,**diff(f)) for seed,f in pa.groupby('run')],'matched_by_seed').to_string(index=False))
# Secondary paired-plane analysis
b=w[w.plane==P12].merge(w[w.plane==P23],on=['setting','run','epoch'],suffixes=('_12','_23'),validate='one_to_one')
both=b[b.setting.isin([F,A]) & (b.bars_12>0) & (b.bars_23>0)]
assert len(both)==341 and np.allclose(both.weight_max_12,both.weight_max_23)
# Compare the two planes in the same epochs. Each plane supplies its own target and segment set.
for view in ('12','23'):
    assert (both['reached_'+view]<=both['observed_anywhere_B_'+view]).all()
rows=[]
for g,t in [(F,both[both.setting==F]),(A,both[both.setting==A]),('pooled plain',both)]:
    rows.append(dict(group=g,shared=len(t),reach12=t.reached_12.sum(),reach23=t.reached_23.sum(),
                     outside12=(t.observed_anywhere_B_12-t.reached_12).sum(),
                     impossible12=(t.observed_anywhere_B_12==0).sum(),
                     outside23=(t.observed_anywhere_B_23-t.reached_23).sum(),
                     fail23=(t.reached_23==0).sum(),impossible23=(t.observed_anywhere_B_23==0).sum()))
print(save(rows,'both_planes').to_string(index=False))
# Compare cycle membership with the stored reductions for both plain groups.
allplain=base[base.bars>0].copy();allplain['seed']=allplain.run.astype(int)
r=pd.concat([pd.read_csv(root/'momentum/expected'/f'{name}.csv') for name in ['original','plain']])
r=r[r.bar==1]
j=allplain.merge(r[['seed','epoch','cycle','reverse','component','pairs']],on=['seed','epoch'],validate='one_to_one')
assert len(j)==341 and (j.pairs_x==j.pairs_y).all() and (j.birth_component_reach==1-j.component).all()
res=save([dict(label=k,loops=len(v),reached=int(v.reached.sum()),birth_component=int(v.birth_component_reach.sum()),
         representative=int((v.cycle==0).sum()),reverse_order=int((v.reverse==0).sum()),all_qualifying=int(v.all_reach.sum()))
         for k,v in [(F,j[j.setting==F]),(A,j[j.setting==A]),('combined',j)]],'representatives')
print(res.to_string(index=False))
# Explained variance and recovery
v=read('nested_by_epoch.csv');t=read('nested_segments.csv.gz')
byseed=v.groupby(['run','m'],as_index=False).agg(variance=('variance','median'),positive=('positive','sum'),hits=('recovered','sum'))
byseed['rate']=byseed.hits/byseed.positive
save(byseed,'nested_by_seed')
outrows=[]
for m,f in v.groupby('m'):
    fseed=byseed[byseed.m==m]
    z=t[t.R>tol]
    rate=(z['P'+str(m)]>=0.9*z.R)
    assert len(z)==f.positive.sum() and int(rate.sum())==f.recovered.sum()
    eligible=f[f.variance>=.95]
    outrows.append(dict(m=m,median_variance=f.variance.median(),windows=len(f),segments=f.segments.sum(),
      positive=len(z),hit=int(rate.sum()),fraction=rate.mean(),seed_mean=fseed.rate.mean(),
      min_run=fseed.rate.min(),max_run=fseed.rate.max(),max_error=f.max_err.max(),
      windows_95=len(eligible),positive_95=eligible.positive.sum(),hits_95=eligible.recovered.sum()))
print(save(outrows,'component_recovery').round(6).to_string(index=False))
