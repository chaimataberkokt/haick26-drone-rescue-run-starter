"""On-policy recurrent PPO using complete simulator episodes."""
from train import rollout,network,batch,TEMP,STD,export
from baseline.helpers import Policy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import argparse

def episode(job):
    params,seed,diff,random_seed=job
    np.random.seed(random_seed)
    return rollout(seed,diff,Policy(params),True)

def collect(folder,iteration,workers):
    from evaluate_local import public_seeds
    with np.load(Path(folder)/'model.bin',allow_pickle=False) as z:
        p=dict(z)
    maps=public_seeds('train')
    rng=np.random.default_rng(381+iteration)
    indices=[25*g+i for g in [0,1,2] for i in rng.choice(25,5,replace=False)]
    jobs=[(p,*maps[i],int(rng.integers(2**30))) for i in indices]
    with ProcessPoolExecutor(workers) as pool:
        for i,ep in enumerate(pool.map(episode,jobs)):
            np.savez(f'runs/roll{iteration}_{i}.npz',*ep)
            print(iteration,jobs[i][1],len(ep[0]),-ep[-1].sum(),flush=True)

def update(model,iteration):
    import torch
    from torch.distributions import Categorical, Normal
    episodes=[]
    for i in range(15):
        with np.load(f'runs/roll{iteration}_{i}.npz') as z:
            episodes.append(tuple(z[k] for k in z.files))
    data=batch(episodes)
    x,slot,cmd,r,route,flight,mask=data
    valid=mask.bool()
    def evaluate():
        logits,mean,v=model(data)
        discrete=Categorical(logits=logits/TEMP)
        control=Normal(mean,torch.from_numpy(STD))
        # Store the pre-clip Gaussian draw. The simulator sees its clipped image.
        logp=discrete.log_prob(slot)+control.log_prob(cmd).sum(-1)
        return logp,v
    with torch.no_grad():
        old,values=evaluate()
        adv=torch.zeros_like(r)
        last=next_v=0.
        for i in reversed(range(r.size(1))):
            delta=r[:,i]+.998*next_v-values[:,i]
            last=(delta+.998*.97*last)*mask[:,i]
            adv[:,i]=last
            next_v=values[:,i]*mask[:,i]
        target=values+adv
        a=adv[valid]
        a=(a-a.mean())/(a.std()+1e-7)
    opt=torch.optim.Adam(model.parameters(),lr=.00025)
    for epoch in range(4):
        logp,v=evaluate()
        ratio=(logp[valid]-old[valid]).exp()
        policy=-torch.minimum(ratio*a,ratio.clamp(.85,1.15)*a).mean()
        loss=policy+.5*(target[valid]-v[valid]).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
        opt.step()
        print('update',iteration,epoch,float(loss.detach()),flush=True)
    export(model,f'runs/ppo{iteration+1}')

def main(args):
    import torch
    model=network()
    model.load_state_dict(torch.load('runs/imitation.pt',map_location='cpu',weights_only=True))
    for i in range(args.rounds):
        if not (i==0 and args.reuse_first):
            collect('runs/imitation' if i==0 else f'runs/ppo{i}',i,args.workers)
        update(model,i)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rounds',type=int,default=2)
    parser.add_argument('--workers',type=int,default=7)
    parser.add_argument('--reuse-first',action='store_true')
    main(parser.parse_args())
