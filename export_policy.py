"""Reconstruct mirrored trials from default training log. Select by training cost."""
import numpy as np
from pathlib import Path
import csv
from train import scales, initial_weights

def shortlist(folder):
    rng=np.random.default_rng(26)
    for _ in range(3):
        rng.permutation(25)
    with (folder/'training.csv').open() as f:
        loss=np.array([float(r['J']) for r in csv.DictReader(f)]).reshape(5,10,3)
    w=initial_weights()
    for percent in (10,25):
        np.save(folder/f'blend{percent}.npy',w+(np.load(folder/'round5.npy')-w)*percent/100)
    w[14]=1.45
    scale=scales()
    np.save(folder/'mean.npy',np.mean([np.load(folder/f'round{i}.npy') for i in range(1,6)],axis=0))
    for epoch in range(5):
        noise=rng.normal(size=(5,len(w)))
        candidates=w + np.array([1,-1])[None,:,None]*noise[:,None,:]*scale
        best=loss[epoch].mean(1).argmin()
        print(epoch+1,best,loss[epoch,best].mean())
        np.save(folder/f'elite{epoch+1}.npy',candidates.reshape(10,-1)[best])
        w=np.load(folder/f'round{epoch+1}.npy')
        scale *= .92

if __name__=='__main__':
    shortlist(Path('runs/search'))
