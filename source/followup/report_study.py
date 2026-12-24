"""Create descriptive summaries of the frozen endpoints from scored, complete runs only."""
from pathlib import Path
from statistics import median
import csv, json
from collections import Counter
ROOT=Path(__file__).resolve().parent
BASE=ROOT/('records' if (ROOT/'records').exists() else 'runs')
def rows(f):
    if not f.exists():return []
    with f.open(newline='') as handle:return list(csv.DictReader(handle))
def save(f,t):
    temp=f.with_suffix('.tmp')
    temp.write_text(t)
    temp.replace(f)
def csvout(name,data):
    if not data:return
    temp=ROOT/(name+'.partial')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
    temp.replace(ROOT/(name+'.csv'))
def describe(z,scale=100):
    return f'{median(z)*scale:.2f} [{min(z)*scale:.2f}, {max(z)*scale:.2f}]' if z else '—'
def report():
    roster=rows(ROOT/'outcomes.csv')
    assert len(roster)==28
    done=[r for r in roster if r['status']=='complete']
    failures=[r for r in roster if r['status']=='failed']
    final=len(done)+len(failures)==28
    c=Counter(r['arm'] for r in done)
    h=['# CIFAR-10 runs in Appendix D.3', '',
       f'**{"Final run accounting" if final else "Interim results"}.** {len(done)} of 28 planned runs have complete scores. {len(failures)} failed. {28-len(done)-len(failures)} remain unscored.',
       '', 'The counts below use completed runs only. The [full roster](outcomes.csv) retains every planned seed, including failed and incomplete runs. The [protocol](protocol.md) defines the outcomes. The first plain-SGD cohort is reported separately.', '',
       '## Second plain-SGD cohort','',
       'A shortfall occurs when no qualifying segment meets the projected bound in weight space. Both comparisons miss it if the largest weight drawdown anywhere in the window reaches both the bar’s bound and the largest projected drawdown, within tolerance.', '',
       '| Seed | Windows | With bar | Shortfalls | Missed by both | Training loss | Test accuracy |',
       '|---:|---:|---:|---:|---:|---:|---:|']
    local=[];ep=[];other=[];panel=[];summaries=[];missed=[]
    for row in done:
        a,s=row['arm'],row['seed']
        folder=BASE/(a+'_'+s)
        obs=rows(folder/'results.csv')
        pairs=rows(folder/'pairs.csv')
        hist=json.loads((folder/'epochs.json').read_text())
        assert len(hist)==200
        if a=='plain':
            assert len(obs)==205
            base=[v for v in obs if v['variant']=='full']
            assert len(base)==int(row['observed'])==41
            h.append(f"| {s} | {len(base)}/41 | {row['with_bar']} | {row['shortfalls']} | {row['missed_both']} | {float(row['loss']):.3f} | {float(row['accuracy_pct']):.2f}% |")
            local+=base
            other+=obs
            for v in base:
                if v['missed_both']=='1':missed.append(f"{s}, epoch {v['epoch']}")
                if v['shortfall']!='1':continue
                pp=[z for z in pairs if z['variant']=='full' and z['epoch']==v['epoch']]
                assert len(pp)==int(v['pairs'])
                panel.extend(pp)
        else:
            assert len(obs)==1
            v=obs[0]
            assert v['variant']=='ends'
            ep.append(dict(**v,training_loss=row['loss'],accuracy_pct=row['accuracy_pct'],
                           best_pct=max(e['accuracy_pct'] for e in hist),
                           last20_min_pct=min(e['accuracy_pct'] for e in hist[-20:]),
                           last20_max_pct=max(e['accuracy_pct'] for e in hist[-20:])))
    if not local:h.append('| — | — | — | — | — | — | — |')
    bar=[v for v in local if int(v['plot_bars'])>0]
    short=[v for v in bar if v['shortfall']=='1']
    counts=Counter(v['seed'] for v in short if v['missed_both']=='1')
    assert len(missed)==sum(counts.values())
    h.extend(['', f"**{len(counts)} of {c['plain']} completed seeds** had at least one shortfall missed by both comparisons over the whole window. Of {len(local)} windows, {len(bar)} had a PC1–PC2 bar, {len(short)} fell short on every qualifying segment and {len(missed)} were missed by both comparisons. {205-len(local)} of 205 planned windows are outside this summary. Windows from the same run are dependent.",''])
    if missed:h+=[('The missed case was ' if len(missed)==1 else 'The missed cases were ')+', '.join(missed)+'.','']
    h+=['| Updates | With bar | Shortfalls | In common with full window | Missed by both |','|---|---:|---:|---:|---:|']
    original={(v['seed'],v['epoch']) for v in short}
    for kind,description in [('full','0–98'),('omit_first','1–98'),('omit_last','0–97'),('omit_both','1–97'),('scheduled','0 and ten saves')]:
        vals=[r for r in other if r['variant']==kind]
        bad={(v['seed'],v['epoch']) for v in vals if v['shortfall']=='1'}
        rec=dict(variant=kind,windows=len(vals),with_bar=sum(int(v['plot_bars'])>0 for v in vals),shortfalls=len(bad),overlap=len(bad&original),missed=sum(r['missed_both']=='1' for r in vals))
        summaries.append(rec)
        h.append(f"| {description} | {rec['with_bar']} | {len(bad)} | {rec['overlap']} | {rec['missed']} |")
    h+=['','The overlap column compares seed and epoch. PCA and the diagram were recomputed for each choice of updates.','']
    if bar:
        q=[r for r in bar if r['component_shortfall']!='']
        h+= [f"Restricting to the connected component of the edge that created the bar gave {sum(int(r['component_shortfall']) for r in q)} shortfalls in {len(q)} evaluable windows. The plot gave a larger drawdown at its own maximiser in {sum(float(v['view_best'])-float(v['w_at_view'])>1.e-6 for v in bar)} of {len(bar)}. Weights gave a larger drawdown at the weight maximiser in {sum(float(v['weight_best'])-float(v['p_at_weight'])>1.e-6 for v in bar)} of {len(bar)}.",'']
    if short:
        eligible=[p for p in panel if p['panel']!='']
        h+=[f"Across shortfalls, the median [range] deficit in percentage points was {describe([float(v['B'])-float(v['M']) for v in short])}. The corresponding death relative to projected diameter was {describe([float(v['relative_death']) for v in short])}%. Prediction drawdown reached the projected reference on {sum(float(v['B'])-float(v['panel'])<=1.e-6 for v in eligible)} of {len(eligible)} defined comparisons across {len(panel)} pairs.",'']
    h+=['## Constant-rate experiments at epoch ends','',
        'G subtracts the largest weight drawdown from the projected bound. H subtracts the same quantity from the projected maximum. The stricter criterion also requires a weight maximum at most 0.000001 and a projected maximum of at least 64%. Differences below use percentage points and the decision threshold is 0.0001 percentage points.','',
        '| Model, momentum | Completed | Bar | Positive G | Stricter criterion | Median G [range] | Median H [range] |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm,title,n in [('m99','CNN 0.99',10),('m90','CNN 0.90',10),('resnet','ResNet-20 0.99',3)]:
        group=[r for r in ep if r['arm']==arm]
        if not group:
            h.append(f'| {title} | 0/{n} | — | — | — | — | — |')
            continue
        h.append(f"| {title} | {len(group)}/{n} | {sum(int(r['plot_bars'])>0 for r in group)} | {sum(int(r['flag']) for r in group)} | {sum(int(r['large']) for r in group)} | {describe([float(r['G']) for r in group])} | {describe([float(r['H']) for r in group])} |")
    h+=['','### Matched CNN comparisons','']
    cc=rows(ROOT/'contrasts.csv')
    if cc:
        joint=Counter((int(v['m99']),int(v['m90'])) for v in cc)
        h += [f"Among {len(cc)} of 10 planned pairs, positive G was observed at both settings in {joint[1,1]}, at 0.99 alone in {joint[1,0]}, at 0.90 alone in {joint[0,1]} and at neither in {joint[0,0]}. The median [range] changes from 0.90 to 0.99 were {describe([float(v['delta_G']) for v in cc])} pp for G and {describe([float(v['delta_H']) for v in cc])} pp for H.",'','[Individual paired changes](contrasts.csv) · [Per-run measurements and training outcomes](epoch_ends.csv)','']
    else:h+=['No complete pairs have been scored.','']
    h+=['The seed is the replication unit. The counts are descriptive. The runs do not identify a dynamical mechanism.']
    csvout('window_sensitivity',summaries)
    csvout('window_outcomes',local)
    csvout('panel_shortfalls',panel)
    csvout('epoch_ends',ep)
    save(ROOT/'RESULTS.md','\n'.join(h)+'\n')
if __name__=='__main__':report()
