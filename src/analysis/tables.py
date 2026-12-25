"""Write the table rows of the paper.

usage: python -B tables.py ARCHIVE residual_threshold.csv OUTDIR
"""
import csv, sys, subprocess, shutil, tempfile
from pathlib import Path
from statistics import median
ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[3])
rows = lambda p: list(csv.DictReader(open(p)))
R = rows(sys.argv[2]); TOL = 1e-6
F = float
def pick(plane, *s): return [r for r in R if r['plane'] == plane and r['setting'] in s]
def loops(g): return [r for r in g if int(r['bars'])]
def write(name, lines):
    (OUT/name).write_text('\n'.join(l if l.startswith('\\') else l + r' \\' for l in lines) + '\n'); print(name); print((OUT/name).read_text())
def pct(x, k=2): return f'{100*F(x):.{k}f}'
def span(v, k=2):
    a, b = f'{min(v):.{k}f}', f'{max(v):.{k}f}'
    return a if a == b else a + '--' + b
def mid(v): return f'{median(v):.2f} [{min(v):.2f}, {max(v):.2f}]'

one, two = 'single epoch, first five', 'single epoch, second five'
lines = []
for label, plane, studies in [
        ('Game', 'PC1-PC2', ['game']),
        ('Plain SGD, epochs', 'PC1-PC2', [one,two]),
        ('Plain SGD, epochs', 'PC2-PC3', [one]),
        ('Epoch ends', 'PC2-PC3', ['epoch ends']),
        ('Epoch ends', 'PC1-PC2', ['epoch ends']),
        (r'Epoch ends, \(0.99\)', 'PC1-PC2', ['constant 0.99'])]:
    g = pick(plane, *studies)
    L = loops(g)
    guaranteed = sum(F(r['ratio']) < 1 for r in L)
    returned = sum(F(r['q_max']) > TOL for r in L)
    reached = sum(F(r['q_max']) >= F(r['bound'])-TOL for r in L)
    assert guaranteed <= returned and reached <= returned
    lines.append(' & '.join([label, plane.replace('-', '--'), f'{len(L)}/{len(g)}',
        span([F(r['ratio']) for r in L]), span([100*F(r['q_max']) for r in L]),
        str(guaranteed),str(returned),str(reached)]))
write('settings.tex', lines)

lines = []
for s in ('19001', '19002', '19003'):
    if lines: lines.append(r'\midrule')
    for k in ('1', '2', '5', '10'):
        a, = [r for r in R if r['run'] == s and r['rate'] == k and r['plane'] == 'PC1-PC2']
        b, = [r for r in R if r['run'] == s and r['rate'] == k and r['plane'] == 'PC2-PC3']
        assert a['bars'] == '0' and b['bars'] == '1' and b['pairs'] == '1'
        lines.append(' & '.join([s, k, pct(a['weight_max'], 3), pct(a['variance']), pct(a['plot_max'], 4), pct(b['variance']), pct(b['bound']),
                                 pct(b['plot_max']), f"{F(b['ratio']):.2f}", pct(b['q_max'])]))
write('rates.tex', lines)

lines = []
for s, model, m in (('constant 0.99', 'CNN', '0.99'), ('constant 0.90', 'CNN', '0.90'), ('ResNet-20 SGD', 'ResNet-20', '0.99')):
    g = pick('PC1-PC2', s)
    lines.append(' & '.join([model, m, str(len(g)), str(len(loops(g))), str(sum(F(r['bound']) - F(r['weight_max']) > TOL for r in g)),
                             mid([100*F(r['bound']) for r in g]), mid([100*F(r['plot_max']) for r in g]), span([100*F(r['weight_max']) for r in g])]))
write('followup.tex', lines)

sure = [l.split('over pairs ')[1].split()[0] for l in open(ROOT/'revision/transfer_checks.txt') if l.startswith('game')]
lines = []
for r, g, f in zip(pick('PC1-PC2', 'game'), sure, rows(ROOT/'tables/gan_fit.csv'), strict=True):
    assert r['run'] == f['seed'] and r['below'] == r['pairs'] and F(g) <= 100*F(r['q_min'])
    lines.append(' & '.join([r['run'], pct(r['variance']), pct(r['bound']), pct(r['plot_max']), r['pairs'], g, pct(r['q_min']), pct(r['q_max']),
                             f"{F(f['gap0']):.3f}", f"{F(f['gap400']):.3f}"]))
write('games.tex', lines)

learn = {r['run']: r for r in rows(ROOT/'tables/learning.csv')}
lines = []
for r in pick('PC2-PC3', 'CNN dense'):
    p, = [x for x in rows(ROOT/'tables/cnn_planes.csv') if x['seed'] == r['run'] and x['rate'] == '10' and x['plane'] == 'PC23']
    assert p['eligible'] == r['pairs'] == '1' and p['best_eligible_end'] == '2000'
    lines.append(' & '.join([r['run'], pct(r['variance']), pct(r['bound']), pct(r['plot_max']), p['best_eligible_start'] + '--2000', f"{F(r['ratio']):.2f}",
                             pct(r['q_max']), f"{F(learn[r['run']]['test_pct']):.2f}"]))
write('cnn.tex', lines)

acc = {(r['arm'], r['seed']): r['accuracy_pct'] for r in rows(ROOT/'followup/outcomes.csv')}
import json
old = {s: f"{json.load(open(ROOT/f'extension/records/{s}/epochs.json'))[-1]['accuracy_pct']:.2f}" for s in map(str, range(221401, 221406))}
lines = []
for s in map(str, range(221401, 221406)):
    a = [r for r in pick('PC1-PC2', two) if r['run'] == s]; b = [r for r in pick('PC1-PC2', 'single epoch, momentum 0.90') if r['run'] == s]
    assert len(a) == len(b) == 41
    lines.append(' & '.join([s, f"{F(acc['plain', s]):.2f}", str(len(loops(a))), str(sum(F(r['weight_max']) > TOL for r in a)), old[s], str(len(loops(b))), str(sum(F(r['weight_max']) > TOL for r in b))]))
write('pairs.tex', lines)

grid = rows(ROOT/'tables/supervised_grid.csv'); lines = []
for s in map(str, range(171301, 171306)):
    g = {int(r['rate']): r for r in grid if r['run'].endswith('seed' + s)}
    lines.append(' & '.join([s, *[pct(g[k]['B']) for k in (1, 2, 5, 10)], pct(g[10]['R']), g[10]['bars'], pct(g[10]['death_share'], 3)]))
print('median rise', median(100*(F(r['B'])) for r in grid if r['rate'] == '10' and 'seed' in r['run']))
write('dense.tex', lines)

lines = []
S = {r['process']: r for r in rows(ROOT/'tables/noise_summary.csv') if r['seed'] == 'all'}
def rng(r, key, k):
    if not r[key + '_median']: return '--'
    m, a, b = (f"{F(r[key+'_'+t]):.{k}f}" for t in ('median', 'min', 'max')); return f'{m} [{a}, {b}]'
for p, label in (('cnn', 'CNNs, first five'), ('walk', 'Random walks'), ('quadratic', 'Noisy descents')):
    r = S[p]
    lines.append(' & '.join([label, f"{r['nonempty']} of {r['n']}", rng(r, 'bars', 0), rng(r, 'bound_pct', 2), rng(r, 'direct_pct', 2), rng(r, 'largest_death_over_step', 2), rng(r, 'peak_pct_diameter', 2)]))
write('gauss.tex', lines)

# Table D.1 shares the classifier performance and geometry export.
with tempfile.TemporaryDirectory() as d:
    subprocess.run([sys.executable,'-B',str(ROOT/'code/export_tables.py'),
                    str(ROOT/'tables'), d, '--classifiers-only'],check=True)
    shutil.copyfile(Path(d)/'paths.tex',OUT/'paths.tex')
