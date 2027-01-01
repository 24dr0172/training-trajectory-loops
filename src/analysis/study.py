"""Check matched periods, pooled comparisons, and the component counts in Section 5."""
import sys, math
from pathlib import Path
def check_text(results):
    import pandas as pd
    match = pd.read_csv(results/'matched_epochs.csv')
    assert len(match)==205 and match.run.nunique()==5
    for lo,hi,n,actual,expect,rate in [(55,75,105,57,'48.982','46.65'),(91,110,100,9,'8.131','8.13')]:
        group = match[match.epoch.between(lo,hi)]
        assert len(group)==n and group.reached_plain.sum()==actual
        assert group.groupby('run').size().eq(hi-lo+1).all()
        assert group.actual_plain.all() and not group.actual_momentum.any()
        assert f'{group.ref_B_plain.sum():.3f}'==expect
        assert f'{100*group.ref_B_plain.mean():.2f}'==rate
        print(f'Epochs {lo}-{hi}: {actual}/{n} reached B, {expect} expected ({rate}%).')
    p=pd.read_csv(results/'plots.csv',dtype={'run':str})
    leading=p[(p.plane=='PC1-PC2') & p.setting.isin(['single epoch, unmatched plain','single epoch, matched plain'])]
    for label,group in leading.groupby('setting'):
        expected = (175,161,14) if label.endswith('unmatched plain') else (166,156,10)
        n = int((group.bars>0).sum())
        reached = int(group.reached.sum())
        assert (n,reached,n-reached)==expected
        print(f'{label}: {n} loop epochs, {reached} reached B, {n-reached} shortfalls.')
    assert len(leading)==410 and leading.actual.sum()==337
    assert math.isclose(leading.ref_R.sum(),335.414,abs_tol=0.0005)
    assert math.isclose(leading.ref_B.sum(),297.782,abs_tol=0.0005)

    joint=pd.read_csv(results/'both_planes.csv').iloc[-1]
    assert joint['group']=='pooled plain' and joint.shared==341
    for plane, expected in [('12',(317,24,0)), ('23',(122,9,210))]:
        counts=tuple(int(joint[k+plane]) for k in ('reach','outside','impossible'))
        assert counts==expected and sum(counts)==joint.shared
    assert joint.fail23==219
    assert ((match.peak_plain==1)&(match.reached_plain==1)).sum()==64
    assert (leading.all_reach==1).sum()==8
    adaptive=pd.read_csv(results/'first_95_variance.csv')
    assert (len(adaptive),adaptive.components.min(),adaptive.components.max(),adaptive.positive.sum(),adaptive.recovered.sum())==(341,18,23,3035,799)
    fixed=pd.read_csv(results/'component_recovery.csv').set_index('m').loc[20]
    assert (fixed.segments,fixed.positive,fixed.hit,fixed.windows_95)==(4644,3035,803,185)
    refs=pd.read_csv(results/'reference_by_length.csv.gz')
    assert len(refs)==14639
    assert abs(match.ref_R_plain.sum()-204.991)<0.0005 and match.ref_R_momentum.sum()==0
    assert match.ref_B_momentum.sum()==0
    assert (match.pairs_plain.sum(),match.pairs_momentum.sum())==(19148,761)
    print("Verified the two planes, interval counts and component choices.")

if __name__ == '__main__':
    check_text(Path(sys.argv[1]))
