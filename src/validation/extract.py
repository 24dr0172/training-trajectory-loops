"""Select final checkpoints from optional raw runs."""
import sys, csv
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def extract(source, dest):
    if dest.exists():
        raise SystemExit('Specify a fresh output directory for selected checkpoints.')
    dest.mkdir(parents=True)
    with (ROOT/'followup/outcomes.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==28
    for row in rows:
        assert row['status']=='complete'
        name=row['arm']+'_'+row['seed']
        with np.load(source/name/'epoch200.npz') as record:
            assert record['steps'][-1]==98
            fields=['weights','logits','steps']
            if row['arm']=='resnet':fields.append('buffers')
            np.savez(dest/(name+'.npz'),**{k:record[k][-1:] for k in fields})

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('Use python -B validation/extract.py /path/to/runs /path/to/fresh/output')
    extract(*map(Path,sys.argv[1:]))
