"""Compare generated table cells and validate the research plots."""
import csv
import json
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
def cells(path):
    def clean(v):
        return (v.strip().replace(r'\ensuremath{-}','-').replace(r'\textless','<')
                .replace(r'\,','').replace('$','').replace(r'\%','%'))
    return [[clean(v) for v in line.rstrip(' \\').split('&')]
            for line in path.read_text().splitlines() if '&' in line]
def diagnostics():
    out=ROOT/'work'
    expected=json.loads((ROOT/'window_checks/table_values.json').read_text())
    required = {'paths': 45, 'common': 2, 'common_groups': 6, 'window_groups': 4, 'nulls': 4, 'topk': 3}
    if len(expected) != 17 or any(len(expected.get(k, [])) != size for k, size in required.items()):
        raise ValueError('Incomplete reference data')
    if any(any(v in ('', '--') for v in row[-2:]) for row in expected['paths']):
        raise ValueError('Missing performance data for the classifier runs')
    for name,rows in expected.items():
        if cells(out/'tex'/(name+'.tex'))!=rows:
            raise ValueError(f'Table cells differ for {name}')
    for name in ('projections','intervals','scale','updates','octagon'):
        doc=(out/'plots'/(name+'.pdf')).read_bytes()
        if not (doc.startswith(b'%PDF-') and doc.rstrip().endswith(b'%%EOF')):
            raise ValueError(f'Invalid plot for {name}')
        with Image.open(out/'plots'/(name+'.png')) as im:
            if im.format!='PNG':
                raise ValueError(name)
            im.verify()
    print('Verified',sum(map(len,expected.values())),'rows in',len(expected),'diagnostic exports and checked five diagnostic plot pairs.')
def matched_outputs(out, expected):
    """Check the exports for Tables 4 and 5 by epoch and compare the aggregate cells to the paper."""
    def read(name):
        with (out / name).open(newline='', encoding='utf-8') as stream:
            yield from csv.DictReader(stream)

    def key(row):
        return row['seed'], row['epoch']

    obs = {key(r): r for r in read('observations.csv')
           if r['group'] == 'plain 0.01' and r['plane'] == '23'}
    if len(obs) != 205:
        raise ValueError('Expected 205 lower-rate matched epochs')

    def collect(name, group_fields, groups, fields):
        found = {g: {} for g in groups}
        for r in read(name):
            group = tuple(r[f] for f in group_fields)
            values = tuple(int(r[f]) for f in fields)
            if group not in found or key(r) in found[group] or min(values) < 0:
                raise ValueError(f'Invalid record in {name}: {r}')
            found[group][key(r)] = values
        if any(rows.keys() != obs.keys() for rows in found.values()):
            raise ValueError(f'Incomplete matched epochs in {name}')
        return found

    refs = [('plain 0.01', '1'), ('plain 0.01', '2'),
            ('plain 0.10', '1'), ('momentum', '1')]
    fixed = collect('fixed_times.csv', ['reference', 'min_marked'],
                    [(g, m) for g in ('plain 0.01', 'plain 0.10', 'momentum') for m in ('1', '2')],
                    ['plain_001', 'plain_010', 'momentum'])
    rules = ['all', 'birth component', 'selected cycle', 'largest drawdown', 'multiple', '61-67 updates']
    choices = collect('segment_choices.csv', ['rule'], [(rule,) for rule in rules],
                      ['eligible', 'measured', 'certified'])

    def positive(rows):
        return [str(sum(x > 0 for x in col)) for col in zip(*rows.values())]

    for group, reference in zip(refs, expected['fixed_times'], strict=True):
        if positive(fixed[group]) != reference[2:]:
            raise ValueError(f'Incorrect fixed-time totals for {group}')
    for rule, reference in zip(rules[:4], expected['segment_choices'], strict=True):
        rows = choices[rule,]
        total = sum(row[0] for row in rows.values())
        if [f'{total:,}', *positive(rows)[1:]] != reference[1:]:
            raise ValueError(f'Incorrect segment totals for {rule}')
    for k, row in obs.items():
        all_counts = tuple(int(row[f]) for f in ('qualifying_segments', 'every_segments', 'endpoint_segments'))
        if choices['all',][k] != all_counts or choices['largest drawdown',][k][0] != 1:
            raise ValueError(f'Inconsistent counts for {k}')
        for rule in rules:
            n, measured, certified = choices[rule,][k]
            if not certified <= measured <= n <= all_counts[0]:
                raise ValueError(f'Invalid segment counts for {k} and {rule}')
        for rule, minimum in (('all', '1'), ('multiple', '2')):
            if fixed['plain 0.01', minimum][k][0] != choices[rule,][k][1]:
                raise ValueError(f'Inconsistent measured returns for {k} and {rule}')
        for label in ('plain 0.10', 'momentum'):
            if any(fixed[label, n][k] != (0, 0, 0) for n in ('1', '2')):
                raise ValueError(f'Unexpected return for {label} reference at {k}')
        if any(fixed['plain 0.01', '2'][k][1:]) or fixed['plain 0.01', '1'][k][2]:
            raise ValueError(f'Unexpected fixed-time return for {k}')
    print('Verified the additional summary and both sets of 1,230 per-epoch records for Tables 4 and 5.')


def short_outputs(out):
    """Check all records independently of the assertions in short_scans.py."""
    import sys
    sys.path.insert(0, str(ROOT))
    try:
        from reproduce import compare
    finally:
        sys.path.pop(0)
    compare(ROOT / 'comparisons' / 'loop_selection.csv', out / 'loop_selection.csv')
    compare(ROOT / 'comparisons' / 'refit_pc23.csv', out / 'refit_pc23.csv')
    for name in ('both_planes.csv', 'cnn_angles.csv', 'cnn_epochs.csv', 'game_scans.csv'):
        compare(ROOT / 'comparisons' / 'short_checks' / name, out / 'short_checks' / name)


def paper():
    out=ROOT/'work/paper'
    expected=json.loads((ROOT/'analysis/table_rows.json').read_text())
    required={'matched_returns':2,'planes':2,'settings':9,'periods':3,'seeds':5,'paths':45,'rates':12,'followup':3,'cnn':5,'pairs':5,'games':5,'dense':5,'gauss':3}
    required.update(matched=3, selections=4, cycles=3, paths_summary=4, rates_summary=5)
    required.update(returns=7, paired=5, projection=3, by_seed=6, fixed_times=4, segment_choices=4, momentum_periods=6)
    if (out/'endpoint_summary.txt').read_text() != (ROOT/'comparisons/expected.txt').read_text():
        raise ValueError('Endpoint summary differs from the reference')
    if (out/'additional_summary.txt').read_text() != (ROOT/'comparisons/additional_expected.txt').read_text():
        raise ValueError('Additional comparison summary differs from the reference')
    if (out/'momentum_summary.txt').read_text() != (ROOT/'comparisons/momentum_expected.txt').read_text():
        raise ValueError('Momentum summary differs from the reference')
    matched_outputs(out, expected)
    short_outputs(out)
    def plot_keys(name):
        with (out/name).open(newline='') as f:
            keys = [tuple(r[k] for k in ('group', 'seed', 'epoch', 'plane')) for r in csv.DictReader(f)]
        if len(keys) != 2465 or len(set(keys)) != len(keys):
            raise ValueError('Missing or duplicate plot records in '+name)
        return set(keys)
    if plot_keys('observations.csv') != plot_keys('plot_results.csv'):
        raise ValueError('The endpoint and cycle records cover different plots')
    print('Verified the endpoint summary and 2,465 matching plot identifiers.')
    if set(expected) != set(required):
        raise ValueError('Incomplete manuscript reference data')
    for name, count in required.items():
        actual=cells(out/'tables'/(name+'.tex'))
        if len(actual)!=count or actual!=expected[name]:
            raise ValueError('Table row mismatch in '+name)
    for name in ('projections','threshold','matched','intervals','octagon'):
        doc=(out/'figures'/(name+'.pdf')).read_bytes()
        if not (doc.startswith(b'%PDF-') and doc.rstrip().endswith(b'%%EOF')):
            raise ValueError('Invalid figure '+name)
        with Image.open(out/'figures'/(name+'.png')) as im:
            assert im.format=='PNG' and im.width>1000
            im.verify()
    print('Verified',sum(required.values()),'rows in',len(required),'table files and five PDF/PNG figure pairs (three in the paper and two additional).')
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--diagnostics']:
        diagnostics()
    else:
        paper()
