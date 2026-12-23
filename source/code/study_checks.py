"""Check statements combining multiple regenerated tables."""
from metrics import OUT,rows
import numpy as np
def read(name): return rows(OUT/(name+'.csv'))
ctrl=read('noise')
orig={r['seed']:r for r in ctrl if r['process']=='cnn'}
shuf=[r for r in ctrl if r['process']=='shuffled']
assert len(orig)==5 and len(shuf)==50
assert sum(int(r['bars'])<int(orig[r['seed']]['bars']) for r in shuf)==48
assert sum(float(r['bound_pct'])>=float(orig[r['seed']]['bound_pct'])-1e-8 for r in shuf)==15
for r in read('cnn_scales'):
    x=orig[r['seed']]
    assert int(x['bars'])==int(r['count']) and int(r['deaths_above_step'])==0
    assert np.isclose(float(x['bound_pct']),float(r['B_pct']))
    assert np.isclose(float(x['direct_pct']),float(r['free_R_pct']))
    assert float(r['three_R_pct'])>float(r['B_pct'])
assert round(np.median([float(x['direct_pct'])-float(x['bound_pct']) for x in orig.values()]),2)==15.8
assert round(np.median([100*(float(x['R'])-float(x['B'])) for x in read('minmax/gan_horizons') if x['last']=='400']),2)==1.41
for plane in read('cnn_planes'):
    if plane['rate']=='10':
        if plane['plane']=='PC12':
            assert float(plane['R_pct'])==0
        else:
            assert plane['eligible']=='1' and float(plane['full_on_eligible_max_pct'])==float(plane['full_on_direct_pct'])==0
grids=read('cnn_grids')
for k,m,n in [(1,0,50),(2,6,25),(5,10,10)]:
    a=[r for r in grids if r['mode']=='offsets' and int(r['rate'])==k]
    assert len(a)==n and sum(int(r['bars'])>0 for r in a)==m
print('Verified controls, median gaps, window comparisons and offsets.')
