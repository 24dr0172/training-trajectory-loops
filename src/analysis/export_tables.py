"""Create the manuscript-facing archive table, compact controls and a machine-checked audit."""
from pathlib import Path
import pandas as pd
import numpy as np
import sys
out=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
def read(stem): return pd.read_csv(out/(stem+'.csv'),dtype={'run':str},float_precision='round_trip')
p=read('plots')
s=read('segment_summary')
assert not s[['B_violations','C_violations','P_violations']].to_numpy().any()
assert (p.subthreshold.fillna(0)==p.certified.fillna(0)).all()
assert (p[p.bars>0].pairs>0).all()
assert read('comparison').differences.sum()==0
assert len(read('matched_epochs'))==205
assert len(read('cycle_recheck'))==341
assert read('pair_validation').pairs.sum()==25058
assert len(p)==1399 and p.pairs.sum()==45176 and p.discarded.sum()==0
assert read('first_95_variance').recovered.sum()==799
assert read('component_recovery').hit.tolist()==[0,44,131,340,803,1696,2743,3035]
a,b,c=[p.setting==('single epoch, '+t) for t in ['first five','second five','momentum 0.90']]
u,v=p.plane=='PC1-PC2',p.plane=='PC2-PC3'
g=p.setting=='game'; e=p.setting=='epoch ends'; h=p.setting=='constant 0.99'
sets=[
('Game',g&u,(5,5,5,5,5,0)),
('Plain SGD, all ten', (a|b)&u,(410,341,0,0,337,317)),
('Plain SGD, first five',a&v,(205,205,0,68,205,68)),
('Epoch ends',e&v,(45,41,0,0,1,0)),
('Epoch ends',e&u,(45,3,0,0,0,0)),
('Epoch ends, constant 0.99',h&u,(10,7,0,0,0,0)),
('Momentum 0.90, matched',c&u,(205,0,0,0,0,0)),
('Plain SGD, matched',b&v,(205,205,0,67,205,66)),
('Momentum 0.90, matched',c&v,(205,205,0,0,0,0))]
records=[];controls=[]
for name,mask,expected in sets:
    tab=p[mask];f=tab[tab.bars>0]
    n=len(f)
    row=[len(tab),n,*[int(f[k].sum()) for k in ['certified','peak','actual','reached']]]
    assert tuple(row)==expected,(name,row)
    records.append(dict(setting=name,plane=tab.plane.iloc[0],plots=len(tab),loops=n,rho_min=f.ratio.min(),rho_max=f.ratio.max(),
        weight_max_Q_min_pct=100*f.q_max.min(),weight_max_Q_max_pct=100*f.q_max.max(),
        guaranteed_C=row[2] if n else None,positive_P=row[3] if n else None,actual_R=row[4] if n else None,
        reached_B=row[5] if n else None,median_pairs=f.pairs.median(),median_of_median_durations=f.median_length.median(),
        median_B_pct=100*f.bound.median(),median_death_over_diameter_pct=100*f.death_share.median(),
        death_le_max_step=f.step_case.sum() if n else None))
    if f.epoch.notna().all() and n:
        for outcome,obs,ref in [('return','actual','ref_R'),('attainment','reached','ref_B')]:
            controls.append(dict(setting=name,plane=tab.plane.iloc[0],outcome=outcome,windows=n,observed=f[obs].sum(),
                 expected_without=f[ref].sum(),expected_with=f[ref+'_wr'].sum(),excess_pp=100*(f[obs]-f[ref]).mean(),
                 extra_peak_yes=f.extra_peak.sum(),midpoint_floor_yes=f.mid_floor.sum(),midpoint_ceil_yes=f.mid_ceil.sum(),
                 both_peak_mid=int((f.extra_peak*f.mid_floor).sum()),shortfalls_hidden_by_maxima=int(f.missed.sum())))
pd.DataFrame(records).to_csv(out/'settings.csv',index=False)
pd.DataFrame(controls).to_csv(out/'controls.csv',index=False)
print('Verified the nine rows of Table D.8 and the inequalities for all qualifying segments.')
print('No discrepancy between threshold and operational certificate.')
print('Windows with different verdicts under the two representative choices:',
      (read('cycle_recheck').forward_reached!=read('cycle_recheck').reverse_reached).sum())
