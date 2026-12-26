"""Run in a fresh directory. No tracked benchmark is overwritten."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RECORD = HERE.parents[1] / 'results' / 'llfa_v6'


def execute(root, check):
    for p in sorted(HERE.glob('*.py')):
        if p.name!='run.py':
            shutil.copyfile(p,root/p.name)
    for p in RECORD.glob('*.csv' if check else 'archive_*.csv'):
        shutil.copyfile(p,root/p.name)
    jobs = ['test_revision']
    if not check:
        jobs += ['verify','fixed','sensitivity','paired','certificates','validation','resources']
    jobs += ['confirm','audit']
    for job in jobs:
        print('Running',job,flush=True)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        env.pop('PYTHONOPTIMIZE',None)
        subprocess.run([sys.executable,job+'.py'],cwd=root,env=env,check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    arg=cli.add_mutually_exclusive_group(required=True)
    arg.add_argument('--check',action='store_true',help='Check committed rows and run numerical tests')
    arg.add_argument('--output',type=Path,help='Recompute all new results in this new directory')
    cfg=cli.parse_args()
    if cfg.check:
        with tempfile.TemporaryDirectory() as root:
            execute(Path(root),True)
    else:
        cfg.output.mkdir(exist_ok=False,parents=True)
        execute(cfg.output.resolve(),False)
