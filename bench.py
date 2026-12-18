"""Use the starter's unmodified evaluate_one for each episode."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,csv,statistics
import evaluate_local as ev
from train import run
import numpy as np

def test(job):
    folder,seed,diff=job
    if folder.suffix=='.npy':
        return run((np.load(folder),seed,diff))
    return ev.evaluate_one(ev.load_agent(folder/'agent.py'),*ev.read_config(),seed,diff)

def evaluate(folder, split, output, workers):
    maps=ev.public_seeds(split)
    output.parent.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers) as pool, output.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['seed','difficulty','feasible','J','status'])
        rows=[]
        jobs=[(folder,*m) for m in maps]
        for m,r in zip(maps,pool.map(test,jobs)):
            rows.append(r)
            writer.writerow([*m,*r])
            f.flush()
    print(folder,split,sum(r[0] for r in rows),'/',len(rows),'mean J',statistics.mean(r[1] for r in rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=Path('baseline'))
    p.add_argument('--split',choices=['sample','val','train'],default='val')
    p.add_argument('--output',type=Path)
    p.add_argument('--workers',type=int,default=7)
    a=p.parse_args()
    evaluate(a.folder,a.split,a.output or Path('runs')/(a.split+'.csv'),a.workers)
