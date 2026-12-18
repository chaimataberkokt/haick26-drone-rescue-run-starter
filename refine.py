"""Second search on hard train scenarios for obstacle steering coefficients."""
from train import run, ev
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import numpy as np

def focus():
    from export_policy import shortlist
    root=Path('runs/search')
    shortlist(root)
    start=np.load(root/'blend25.npy')
    maps=ev.public_seeds('train')[50:]
    rng=np.random.default_rng(19)
    ids=rng.permutation(25)[:12].reshape(4,3)
    candidates=np.tile(start,(4,2,1))
    steps=rng.normal(size=(4,5))*[.65,.95,.3,.55,.16]
    candidates[:,:,[12,13,25,26,27]]+=np.array([1,-1])[None,:,None]*steps[:,None,:]
    jobs=[(w,*maps[i]) for pair,subset in zip(candidates,ids) for w in pair for i in subset]
    with ProcessPoolExecutor(7) as pool, (root/'focus.csv').open('w',newline='') as stream:
        log=csv.writer(stream)
        log.writerow(['direction','sign','seed','difficulty','feasible','J','status'])
        cost=[]
        for i,(job,result) in enumerate(zip(jobs,pool.map(run,jobs))):
            log.writerow([i//6,1 if i%6<3 else -1,*job[1:],*result])
            stream.flush()
            cost.append(result[1])
    loss=np.reshape(cost,(8,3)).mean(1)
    print(loss,flush=True)
    np.save(root/'focus.npy',candidates.reshape(8,-1)[loss.argmin()])

if __name__=='__main__':
    focus()
