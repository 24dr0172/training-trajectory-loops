"""Check window boundaries, qualifying segments and prediction distances using the saved inputs."""
import os,sys,subprocess
from pathlib import Path
if not __debug__:raise SystemExit('Use assertions.')
folder=Path(__file__).resolve().parent
for script in ('check_windows','check_boundaries','measure','segment_checks'):
    subprocess.run([sys.executable,'-B',str(folder/(script+'.py'))],cwd=folder.parent,
                   env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True)
