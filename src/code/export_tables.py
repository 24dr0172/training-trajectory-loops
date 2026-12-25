"""Export classifier, sampling and study diagnostics from the CPU run. See README.md."""
import argparse
import csv
from pathlib import Path
from statistics import median

def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path)
parser.add_argument("destination", type=Path)
parser.add_argument("--classifiers-only",action="store_true",help="write the classifier rows without reading game diagnostics")
args = parser.parse_args()
TABLES = args.results
target = args.destination
target.mkdir(exist_ok=True, parents=True)
records = rows(TABLES/'intervals.csv')
studies = rows(TABLES/'resnet20.csv')
series = {(int(x['seed']),int(x['per_epoch']),x['plane']):x for x in studies}
assert len(series)==24 and all(x['full_bars']=='0' for x in studies)

def percent(val,digits=2):
    return f"{float(val)*100:.{digits}f}"

def line(f,values):
    print(' & '.join(map(str,values)) + r' \\',file=f)

learning={r["run"]:r for r in rows(TABLES/"learning.csv")}
def perf(name):
    if name not in learning:
        raise ValueError(f"Missing final training loss and test accuracy for {name}")
    r=learning[name]
    loss=float(r["final_loss"])
    return [f"{loss:.3f}" if loss>=.001 else "$<0.001$",f"{float(r['test_pct']):.2f}"]

def tables():
    methods = {'PC12':'PC1--PC2','PC23':'PC2--PC3'}
    common = {x['name'] for x in records}
    assert len(common)==45
    with (target/'common.tex').open('w') as f:
        for m,label in methods.items():
            s = [x for x in records if x['method']==m and x['name'] in common]
            assert len(s)==45 and all(x['status']=='ok' for x in s)
            g = [float(x['gap_pp']) for x in s]
            h = [float(x['direct_pp']) for x in s]
            counts = [sum(int(x[k]) for x in s) for k in ('nontrivial','gap','direct')]
            ref, = [x for x in rows(TABLES/'summary.csv') if x['sample']=='all' and x['method']==m]
            assert counts==[int(ref[k]) for k in ('B_above_tolerance','gap','direct')]
            line(f,[label,*counts,f'{median(g):.2f}',f'$[{min(g):.2f}, {max(g):.2f}]$',f'{median(h):.2f}'])
    by = {(x['name'],x['method']):x for x in records}
    order = {'mlp2_mnist':'MLP','smallcnn_cifar10':'CNN','smallcnn':'CNN',
             'resnet18_cifar10':'ResNet-18', 'resnet20':'ResNet-20'}
    opt = {'sgd':'SGD (0.01, 0)','sgd_momentum':'SGD (0.01, 0.9)','adam':'Adam','adamw':'AdamW',
           'edge_of_stability':'SGD (0.08, 0)','extreme_momentum':'SGD (0.03, 0.99)'}
    roster = []
    for x in records:
        if x['method']!='PC12':
            continue
        n=x['name']
        a,t,u=('resnet20','adamw',n) if n.isnumeric() else n.split('__')
        roster.append((list(order).index(a),list(opt).index(t),int(u.removeprefix('seed')),n))
    assert len(roster)==45
    with (target/'paths.tex').open('w') as f:
        prev=None
        for a,t,seed,n in sorted(roster):
            if prev is not None and prev!=a:
                print(r'\midrule',file=f)
            x,y=by[n,'PC12'],by[n,'PC23']
            assert x['best_full']==y['best_full']
            vals=[x['best_full'],x['B'],x['best_view'],y['B'],y['best_view']]
            line(f,[list(order.values())[a],list(opt.values())[t],str(seed),
                    *[percent(v,3) for v in vals],*perf(n)])
            prev=a
    with (target/'rates.tex').open('w') as f:
        for seed in (19001,19002,19003):
            if seed!=19001: print(r'\midrule',file=f)
            for rate in (1,2,5,10):
                a,b=[series[seed,rate,key] for key in ('PC1-PC2','PC2-PC3')]
                assert a['plot_bars']=='0' and b['plot_bars']=='1'
                assert a['flag']=='0' and b['flag']=='1'
                line(f,[seed,rate,percent(a['full_best'],3),
                        percent(a['variance']),percent(a['plot_best'],4),
                        percent(b['variance']),f"{float(b['plot_q']):.3f}",percent(b['plot_bound']),
                        percent(b['plot_best']),
                        f"{float(b['gap_pp']):.2f}",f"{float(b['direct_pp']):.2f}"])
tables()
if args.classifiers_only:
    raise SystemExit(0)
def select(name):return rows(TABLES/(name+'.csv'))
def pct(x):return f'{float(x):.2f}'
def summary(row,key,precision=2):
    m,low,top=[row[key+'_'+suffix] for suffix in ('median','min','max')]
    if not m:return '--'
    def fmt(x):return f'{float(x):.{precision}f}'
    return fmt(m)+' ['+fmt(low)+', '+fmt(top)+']'
with (target/'dense.tex').open('w') as f:
    runs=select('supervised_grid')
    for name in dict.fromkeys(x['run'] for x in runs):
        a={int(x['rate']):x for x in runs if x['run']==name}
        if '__seed' in name:
            label=name.split('seed')[-1]

        else:
            continue
        line(f,[label,*[percent(a[k]['B']) for k in (1,2,5,10)],percent(a[10]['R']),a[10]['bars'],*perf(label)])
with (target/'cnn-checks.tex').open('w') as f:
    for x in select('cnn_scales'):
        r,=[k for k in select('cnn_planes') if k['seed']==x['seed'] and k['rate']=='10' and k['plane']=='PC23']
        assert int(r['eligible'])==1 and float(r['full_on_eligible_max_pct'])==0
        u,v=x['min_updates'],x['max_updates']
        line(f,[x['seed'],f"{float(x['max_death_pct']):.2f}",x['pairs'],u if u==v else u+'--'+v,
                pct(x['onepct_R_pct']),pct(x['three_R_pct']),pct(r['B_pct']),pct(r['R_pct']),
                r['best_eligible_start'],r['direct_start']])
with (target/'games.tex').open('w') as f:
    for r in select('minmax/gan_horizons'):
        if r['last']!='400':continue
        p,=[v for v in select('minmax/projection') if v['run']=='gan'+r['seed']]
        line(f,[r['seed'],percent(r['B']),r['bar_start']+'--'+r['bar_end'],percent(r['bar_R']),
                r['start']+'--'+r['end'],percent(r['R']),percent(r['peak_share'],1),
                percent(p['bound']),percent(p['direct'])])
with (target/'fit.tex').open('w') as f:
    for r in select("gan_fit"):
        line(f,[r["seed"],pct(r["rho_pct"]),r["pairs"],pct(r["min_pct"]),pct(r["max_pct"]),pct(r["cert_pct"]),*[f"{float(r[k]):.3f}" for k in ["gap0","gap400"]]])
with (target/'noise.tex').open('w') as f, (target/'noise-scale.tex').open('w') as g:
    for r in select('noise_summary'):
        if r['seed']!='all':continue
        title={'cnn':'CNN','shuffled':'Shuffled','walk':'Walk','quadratic':'Quadratic'}[r['process']]
        line(f,[title,r['nonempty']+'/'+r['n'],summary(r,'bars',0),summary(r,'bound_pct'),summary(r,'direct_pct')])
        line(g,[title,summary(r,'median_step',4),summary(r,'largest_death_over_step',3),
                summary(r,'peak_pct_diameter',2 if title=='Quadratic' else 4)])

with (target/'short.tex').open('w') as f:
    for m,title in zip(("cnn","walk","quadratic","shuffled"),
                       ("CNN","Walk","Quadratic","Shuffled"),strict=True):
        group=[r for r in select("control_checks") if r["process"]==m]
        def mid(key):
            return pct(median(float(r[key]) for r in group))
        count=sum(int(r["short_pairs"] or 0)>0 for r in group)
        line(f,[title,mid("step_pct"),mid("triple_max_pct"),mid("short_max_pct"),
                (str(count)+"/"+str(len(group))) if m!="walk" else "--"])
