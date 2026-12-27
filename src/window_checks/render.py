"""Render figures and tables after reproduce.py verifies the inputs. Recompute performance from training records and use reference values for the other rows."""
from pathlib import Path
import os,shutil,subprocess,sys,tempfile
base=Path(__file__).resolve().parents[1]
def run():
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder)
        shutil.copytree(base/'tables',p/'work')
        shutil.copytree(base/'code',p/'code')
        for name in ('data','window_checks'):
            (p/name).symlink_to(base/name,target_is_directory=True)
        (p/'work/minmax').symlink_to(base/'minmax',target_is_directory=True)
        # Rebuild the learning rows from the source logs even in the fast replay.
        sys.path[:0] = [str(base/'code'), str(base)]
        from diagnostics import classifiers
        from metrics import write
        from reproduce import compare
        write(p/'work/learning.csv', classifiers())
        compare(base/'tables/learning.csv', p/'work/learning.csv')
        for name in ('plots','dense_plots','update_plot','export_tables'):
            args=[str(p/'work'),str(p/'work/tex')] if name=='export_tables' else []
            subprocess.run([sys.executable,'-B',str(p/'code'/(name+'.py')),*args],cwd=p,
                           env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(p/'cache')),check=True)
        for d in ('plots','tex'):
            shutil.copytree(p/'work'/d,base/'work'/d,dirs_exist_ok=True)
if __name__=='__main__':run()
