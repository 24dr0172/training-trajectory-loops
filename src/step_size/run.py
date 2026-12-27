"""Run a queue of declared seeds: python run.py 221401 221402. One lock per seed."""
import fcntl,hashlib,sys
from train import inputs,train,ROOT,OUT,JOBS,report
for line in (ROOT/'frozen.sha256').read_text().splitlines():
    h,f=line.split('  ')
    assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f
seeds=[int(s) for s in sys.argv[1:]]
assert seeds and all(('plain10',s) in JOBS for s in seeds)
ds=inputs()
OUT.mkdir(exist_ok=True)
for seed in seeds:
    folder=OUT/f'plain10_{seed}'
    with (OUT/f'{seed}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (folder/'trained.json').exists() and not (folder/'failed.json').exists():
            report(f'Starting {seed}')
            train('plain10',seed,ds,folder)
report('Queue finished')
