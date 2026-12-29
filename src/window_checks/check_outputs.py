"""Compare generated table cells and validate the research plots."""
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
        raise ValueError('Missing performance data for the runs in Table D.1')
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
def paper():
    out=ROOT/'work/paper'
    expected=json.loads((ROOT/'analysis/table_rows.json').read_text())
    required={'matched_returns':2,'planes':2,'settings':9,'periods':3,'seeds':5,'paths':45,'rates':12,'followup':3,'cnn':5,'pairs':5,'games':5,'dense':5,'gauss':3}
    required.update(matched=3, selections=4, cycles=3, paths_summary=4, rates_summary=5)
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
    print('Verified',sum(required.values()),'rows in',len(required),'table files and five PDF/PNG figure pairs.')
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--diagnostics']:
        diagnostics()
    else:
        paper()
