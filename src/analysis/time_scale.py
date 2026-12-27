"""Weight returns when fewer states of each matched epoch are kept (Appendix C.5).

Reads only stored distances and inner products. Keeps every k-th state of the 205 epochs in each
of the three matched conditions, and averages the cosine between the net updates of consecutive
epochs in the 18 classifiers trained with SGD at learning rate 0.01.
Run without arguments to compare with the reference rows, or give an output directory.
"""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(var,'1')
from pathlib import Path
import csv, math, sys
import numpy as np
from scipy.spatial.distance import squareform
from theorem_checks import scan
from update_directions import epochs

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-6
SPACINGS = (1,2,5,10,20)
SEEDS = range(221401,221406)
CONDITIONS = ('plain_0.01','plain_0.10','momentum_0.01')
MODELS = ('mlp2_mnist','smallcnn_cifar10','resnet18_cifar10')
RETURNS = ['condition','run','epoch','spacing','states','weight_max','starts_with_return']
DIRECTIONS = ['model','optimizer','run','mean_cosine']

def paths():
    """Yield the 99 by 99 distance array of each matched epoch in the three conditions."""
    for condition,seed,epoch,d in epochs():
        yield condition+'_0.01',seed,epoch,d
    for seed in SEEDS:
        with np.load(ROOT/f'step_size/records/{seed}/windows.npz',allow_pickle=False) as f:
            numbers,rows = f['epochs'].tolist(),f['distances']
        assert numbers==[*range(55,76),*range(91,111)]
        for epoch,row in zip(numbers,rows,strict=True):
            yield 'plain_0.10',seed,epoch,squareform(row)

def thin(d,spacing,start=0):
    """Largest weight drawdown over all segments of the states start, start+spacing, ..."""
    return max(float(scan(d[start::spacing,start::spacing])[1].max()),0.)

def returns():
    """One row per epoch and spacing. The last field marks each possible first state by 0 or 1."""
    rows = []
    for condition,seed,epoch,d in paths():
        for k in SPACINGS:
            values = [thin(d,k,start) for start in range(k)]
            rows.append([condition,seed,epoch,k,len(range(0,99,k)),values[0],
                         'x'+''.join(str(int(v>TOL)) for v in values)])
    return rows

def directions():
    """Mean cosine between the net updates of consecutive epochs in each run."""
    rows = []
    for model in MODELS:
        for optimizer in ('sgd','sgd_momentum'):
            files = sorted((ROOT/'data/cohort').glob(f'{model}__{optimizer}__seed*__stepgram.npy'),
                           key=lambda p:int(p.name.split('__seed')[1].split('__')[0]))
            assert len(files)==3
            for file in files:
                gram = np.load(file,allow_pickle=False).astype(float)
                length = np.sqrt(np.diag(gram))
                rows.append([model,optimizer,int(file.name.split('__seed')[1].split('__')[0]),
                             float((np.diag(gram,1)/(length[:-1]*length[1:])).mean())])
    return rows

def report(rows,turns):
    """Build the rows of Table C.2 and check the other numbers quoted with it."""
    lines,count,starts = [],{},{}
    names = {1:'Every state',2:'Every 2nd',5:'Every 5th',10:'Every 10th',20:'Every 20th'}
    for k in SPACINGS:
        cells = [names[k],str(len(range(0,99,k)))]
        for condition in CONDITIONS:
            chosen = [r for r in rows if r[0]==condition and r[3]==k]
            assert len(chosen)==205
            hit = np.array([r[5]>TOL for r in chosen])
            count[condition,k] = [int(sum(h for h,r in zip(hit,chosen) if r[1]==seed)) for seed in SEEDS]
            starts[condition,k] = np.array([[int(c) for c in r[6][1:]] for r in chosen]).sum(axis=0)
            assert starts[condition,k][0]==hit.sum()
            cells.append(str(hit.sum()))
            if condition!='momentum_0.01':
                cells.append(f'{100*np.median([r[5] for r in chosen]):.2f}')
        lines.append(' & '.join(cells))
    assert not any(starts['momentum_0.01',k].any() for k in SPACINGS)
    assert count['plain_0.01',10]==[27,26,28,21,21]
    assert (starts['plain_0.01',10].min(),starts['plain_0.01',10].max())==(89,123)
    assert (starts['plain_0.10',5].min(),starts['plain_0.10',5].max())==(3,12)
    quoted = {('mlp2_mnist','sgd'):('0.89','0.90'),('mlp2_mnist','sgd_momentum'):('0.48','0.51'),
              ('smallcnn_cifar10','sgd'):('0.33','0.36'),('smallcnn_cifar10','sgd_momentum'):('0.02','0.02'),
              ('resnet18_cifar10','sgd'):('0.06','0.07'),('resnet18_cifar10','sgd_momentum'):('-0.02','-0.01')}
    for key,expected in quoted.items():
        values = [r[3] for r in turns if (r[0],r[1])==key]
        found = f'{min(values):.2f}',f'{max(values):.2f}'
        assert found==expected,(key,found)
        print(f'{key[0]:18s}{key[1]:14s}cosine between consecutive epochs {found[0]} to {found[1]}')
    print(*lines,sep='\n')
    return lines

def compare(name,fields,rows):
    with (ROOT/'analysis'/name).open(newline='') as f:
        expected = list(csv.reader(f))
    assert expected[0]==fields and len(expected)==len(rows)+1
    for left,right in zip(expected[1:],rows,strict=True):
        for a,b in zip(left,right,strict=True):
            assert math.isclose(float(a),b,rel_tol=1e-7,abs_tol=1e-8) if isinstance(b,float) else a==str(b),left

def main():
    tables = {'time_scale.csv':(RETURNS,returns()),'epoch_directions.csv':(DIRECTIONS,directions())}
    lines = report(tables['time_scale.csv'][1],tables['epoch_directions.csv'][1])
    if len(sys.argv)>1:
        folder = Path(sys.argv[1])
        folder.mkdir(parents=True,exist_ok=True)
        for name,(fields,rows) in tables.items():
            with (folder/name).open('w',newline='') as f:
                csv.writer(f,lineterminator='\n').writerows([fields,*rows])
        (folder/'time_scale_rows.txt').write_text('\n'.join(lines)+'\n')
    for name,(fields,rows) in tables.items():
        compare(name,fields,rows)
    print('Time scale checks match the',sum(len(rows) for _,rows in tables.values()),'reference rows.')

if __name__=='__main__':
    main()
