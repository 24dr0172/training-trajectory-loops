"""Verify the counts in the paper with the stored segment and sampling records."""
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-6

def read(p):
    with (ROOT / p).open(newline='') as f:
        return list(csv.DictReader(f))

def check(path):
    records = read(path)
    assert len(records) == 1399
    key = lambda r: (r['seed'], r['epoch'])
    first = {key(r): r for r in read('window_checks/expected/window_audit.csv')}
    second = {key(r): r for r in read('followup/window_outcomes.csv') if int(r['plot_bars'])}
    selected = {(r['run'], r['epoch']): r for r in records if r['setting'].startswith('single epoch') and
                r['plane'] == 'PC1-PC2' and int(r['bars'])}
    assert len(first) == 175 and len(second) == 166 and set(selected) == set(first) | set(second)
    missed = read('momentum/expected/original.csv') + read('momentum/expected/plain.csv')
    missed = {key(r) for r in missed if int(r['miss'])}
    outside = {k for k, r in first.items() if not int(r['scan_in_Q'])}
    # Recover membership from the stored endpoints. Use the full 99-state variant.
    for seed in sorted({k[0] for k in second}):
        pairs = read(f'followup/records/plain_{seed}/pairs.csv')
        edges = {(r['epoch'],int(r['start']),int(r['end'])) for r in pairs if r['variant']=='full'}
        for k, r in second.items():
            if seed==k[0] and (k[1],int(r['p_start']),int(r['p_end'])) not in edges:
                outside.add(k)
    short = set()
    over = set()
    for k, r in selected.items():
        if k in first:
            x = first[k]
            m = float(x['M_pct']) / 100
            b = float(x['B_pct']) / 100
            diff = (float(x['scan_projected_pct']) - float(x['scan_weight_pct'])) / 100
        else:
            x = second[k]
            m, b = float(x['M']), float(x['B'])
            diff = float(x['view_best']) - float(x['w_at_view'])
        assert abs(m-float(r['q_max'])) < 1e-7 and abs(b-float(r['bound'])) < 1e-7
        if m < b - TOL:
            short.add(k)
        if diff > TOL:
            over.add(k)
    assert len(short)==24 and len(over & short)==24 and len(over-short)==316
    assert len(missed)==4 and missed <= short and missed <= outside and len(outside)==172
    print('Direct scan: 24/24 and 316/317. Outside qualifying set: 172/341, including all four missed cases.')
    loop = [r for r in records if int(r['bars'])]
    for r in loop:
        assert float(r['ratio']) < 1 if int(r['below']) else float(r['ratio']) >= 1
        assert int(r['peak_condition']) >= int(r['below'])
        assert (int(r['below'])==int(r['pairs'])) if r['setting']=='game' else not int(r['below'])
    for desc, group, expected in [
        ('Epoch ends PC2-PC3', [r for r in loop if r['setting']=='epoch ends' and r['plane']=='PC2-PC3'],(41,0,1,0,0,0)),
        ('Plain SGD PC1-PC2', list(selected.values()), (341,0,337,317,0,0)),
        ('Plain SGD PC2-PC3', [r for r in loop if r['setting']=='single epoch, unmatched plain' and r['plane']=='PC2-PC3'],(205,0,205,68,68,65)),
        ('Plain matched PC2-PC3', [r for r in loop if r['setting']=='single epoch, matched plain' and r['plane']=='PC2-PC3'],(205,0,205,66,67,64)),
        ('Momentum PC2-PC3', [r for r in loop if r['setting']=='single epoch, momentum 0.90' and r['plane']=='PC2-PC3'],(205,0,0,0,0,0)),
        ('Game PC1-PC2', [r for r in loop if r['setting']=='game'],(5,5,5,0,5,0))]:
        hit = lambda r: float(r['q_max']) >= float(r['bound'])-TOL
        peak = lambda r: int(r['peak_condition'])>0
        result = (len(group), sum(int(r['below'])>0 for r in group), sum(float(r['q_max'])>TOL for r in group),
                  sum(map(hit,group)),sum(map(peak,group)),sum(hit(r) and peak(r) for r in group))
        assert result == expected, (desc,result)
        print(desc,'(loops, guaranteed, observed, met plot bound, peak condition, last two together)', result)
    assert sum(float(r['q_min'])<float(r['bound'])-TOL and hit(r) for r in selected.values())==309
    sample = [r for r in read('minmax/gan_sampling.csv') if int(r['stride'])==10]
    assert len(sample)==5 and all(int(r['checkpoints'])==41 and float(r['H_pp'])>100*TOL for r in sample)
    for name, v in [('fixed_G_pp',4.87),('G_pp',2.02)]:
        assert [(r['seed'],round(float(r[name]),2)) for r in sample if float(r[name])>100*TOL]==[('4',v)]
    print('Every tenth update: only seed 4, 4.87 points on fixed axes and 2.02 on refitted axes.')

if __name__ == '__main__':
    check(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/'analysis/residual_threshold.csv')
