"""Numerical replay including controls, table export and full-precision checks."""
from windows import *
import report,scale,topk
def compare(reference,current):
    import math
    with reference.open() as a,current.open() as b:
        for n,(left,right) in enumerate(zip(csv.reader(a),csv.reader(b),strict=True),1):
            for k,(x,y) in enumerate(zip(left,right,strict=True)):
                if x==y:continue
                try:
                    if math.isclose(float(x),float(y),rel_tol=1e-7,abs_tol=1e-8):continue
                except ValueError:pass
                raise ValueError((reference.name,n,k,x,y))
    print('Checked',reference.name,flush=True)
def verify():
    for row in (HERE/'frozen.sha256').read_text().splitlines():
        h,name=row.split('  ')
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
    for group in ('original','plain','cos90'):analyse(group)
    scale.complete()
    report.epoch_groups()
    report.audit()
    report.report()
    topk.run()
    files=['original','plain','cos90','per_seed','cos90_epoch_ends','scale','dense_screen','topk']
    files += [n+'_controls' for n in files[:3]]
    for name in files:
        compare(HERE/'expected'/(name+'.csv'),OUT/(name+'.csv'))
    print('All matched runs, 615 observed windows and 49,200 controls agree.')
if __name__=='__main__':verify()
