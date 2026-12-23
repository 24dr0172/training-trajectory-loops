"""Regenerate article plots and TeX tables quickly from reference data after checking SHA256SUMS."""
from pathlib import Path
import os,shutil,subprocess,sys,tempfile
base=Path(__file__).resolve().parents[1]
def run():
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder)
        shutil.copytree(base/'tables',p/'work')
        shutil.copytree(base/'code',p/'code')
        for name in ('data','revision'):
            (p/name).symlink_to(base/name,target_is_directory=True)
        (p/'work/minmax').symlink_to(base/'minmax',target_is_directory=True)
        for name in ('plots','dense_plots','update_plot','export_tables'):
            args=[str(p/'work'),str(p/'work/tex')] if name=='export_tables' else []
            subprocess.run([sys.executable,'-B',str(p/'code'/(name+'.py')),*args],cwd=p,
                           env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(p/'cache')),check=True)
        for d in ('plots','tex'):
            shutil.copytree(p/'work'/d,base/'work'/d,dirs_exist_ok=True)
if __name__=='__main__':run()
