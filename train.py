"""Mirrored random search, one pass over 75 public training maps."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, csv
import numpy as np
import evaluate_local as ev
from baseline.helpers import Policy
from rescue_run.env.training_v2_adapter import TrainingV2ActionAdapter

class Rollout:
    def __init__(self, config):
        self.adapter = TrainingV2ActionAdapter(Policy(self.weights), config)
    def act(self, obs):
        return self.adapter.act(obs)

def run(job):
    w,seed,diff = job
    Rollout.weights = w
    return ev.evaluate_one(Rollout, *ev.read_config(), seed, diff)

def initial_weights():
    """Fixed training initialization from the V1 CEM checkpoint."""
    return np.array([-3.0311911188914236, 0.46500656698038717, 0.6796079939423667, 1.430103486033637, 0.30439883432117987, -3.5441494790497643, 0.4326373718919056, -0.7547381698049046, 1.4305046251640143, 0.45897848534916164, 0.40488184610374023, 0.6792948363038117, -3.036224581176193, 1.8045930536470736, 2.838455515346306, -0.19456969495148901, -0.26229162420958896, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

def scales():
    return np.array([.20,.12,.23,.18,.15,.12,.17,.20,.30,.18,.12,.10,.45,.42,.32,.19,.15,
                    .15,.09,.25,.23,.16,.14,.35,.10,.15,.45,.14,.16,.25,.25])

def train(workers, seed, out):
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    maps=ev.public_seeds('train')
    batches=np.array([rng.permutation(25)+25*i for i in range(3)]).T.reshape(5,5,3)
    w=initial_weights()
    # Recenter the saturated V1 climb bias near the edge of the action range.
    w[14]=1.45
    scale=scales()
    with ProcessPoolExecutor(workers) as pool, (out/'training.csv').open('w',newline='') as stream:
        log=csv.writer(stream)
        log.writerow(['round','direction','sign','seed','difficulty','feasible','J','status'])
        for epoch,batch in enumerate(batches):
            noise=rng.normal(size=(5,len(w)))
            candidates=w + np.array([1,-1])[None,:,None]*noise[:,None,:]*scale
            jobs=[(candidate,*maps[idx]) for pair,ids in zip(candidates,batch)
                  for candidate in pair for idx in ids]
            scores=[]
            for n,(job,result) in enumerate(zip(jobs,pool.map(run,jobs))):
                log.writerow([epoch,n//6,1 if n%6<3 else -1,*job[1:],*result])
                stream.flush()
                scores.append(result[1])
            loss=np.reshape(scores,(5,2,3)).mean(axis=2)
            elite=loss.min(1).argsort()[:3]
            delta=loss[elite,1]-loss[elite,0]
            w += .38*scale*(delta@noise[elite])/max(.03, np.linalg.norm(delta))
            np.save(out/f'round{epoch+1}.npy',w)
            print(epoch+1,loss,flush=True)
            scale *= .92

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=7)
    p.add_argument('--seed',type=int,default=26)
    p.add_argument('--out',type=Path,default=Path('runs/search'))
    a=p.parse_args()
    train(a.workers,a.seed,a.out)
