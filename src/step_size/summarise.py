"""Primary and secondary outcomes of protocol.md from results/*.csv."""
from pathlib import Path
import pandas as pd
H=Path(__file__).resolve().parent; T=1e-6
d=pd.concat(pd.read_csv(H/f'results/{a}.csv') for a in ('plain_0.01','plain_0.10','momentum_0.01') if (H/f'results/{a}.csv').exists())
g=d.groupby(['condition','seed'],sort=False); n=lambda f:g.apply(f,include_groups=False)
t=pd.DataFrame({'returned':n(lambda x:(x.weight_max>T).sum()),'returned>1%':n(lambda x:(x.weight_max>.01).sum()),'loop12':n(lambda x:(x.bars_12>0).sum()),
 'loop12_noreturn':n(lambda x:((x.bars_12>0)&(x.weight_max<=T)).sum()),'loop23':n(lambda x:(x.bars_23>0).sum()),'q23_return':n(lambda x:(x.q_max_23>T).sum()),
 'peak23':n(lambda x:(x.peak_23>T).sum()),'resid23':n(lambda x:(x.residual_23>T).sum()),'loop95':n(lambda x:(x.bars_95>0).sum()),'resid95':n(lambda x:(x.residual_95>T).sum()),
 'loop_weights':n(lambda x:(x.bars_all>0).sum()),'acc':g.final_accuracy.first(),'loss':g.final_loss.first()})
print(t.to_string()); print(t.drop(columns=['acc','loss']).groupby('condition',sort=False).sum().to_string())
c=['weight_max','weight_length','cosine','net_over_path','loss_lag','bound_12','death_share_12','variance_12','bound_23','death_share_23','variance_23','q_max_23','pairs_23','components95','bound_95','residual_95','q_max_95','bound_all']
print(d.groupby('condition',sort=False)[c].agg(['median','min','max']).T.unstack().round(4).to_string())
r=t.loc['plain_0.10'].returned if 'plain_0.10' in t.index.get_level_values(0) else None
if r is not None: print('READING:', 'returns survive the change of step size' if (r>=37).all() else 'step size alone removes the returns' if (r<=4).all() else 'mixed')
