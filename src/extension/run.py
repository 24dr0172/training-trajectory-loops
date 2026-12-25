import fcntl,hashlib
from train import inputs,train,ROOT,OUT,JOBS,report
with (ROOT/'runner.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for line in (ROOT/'frozen.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
    ds=inputs()
    for arm,seed in JOBS:
        folder=OUT/f'{arm}_{seed}'
        if not (folder/'trained.json').exists() and not (folder/'failed.json').exists():
            report(f'Starting {seed}')
            train(arm,seed,ds,folder)
    report('Queue finished')
