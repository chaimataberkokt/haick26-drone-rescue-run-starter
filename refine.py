"""On-policy joint PPO using the unchanged official training environment and rewards."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from baseline.helpers import Policy,tokens,flight_input
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path

SIGMA=.09

def episode(job):
    from rescue_run.env.gym_training_v2 import DroneRescueTrainingV2Env
    params,seed,diff,random_seed=job
    rng=np.random.default_rng(random_seed)
    net=Policy(params)
    env=DroneRescueTrainingV2Env(split='train')
    x,_=env.reset(seed=seed,options={'map_seed':seed,'difficulty':diff})
    rows=[]
    while True:
        tasks=tokens(x)
        logits=net.forward('route',tasks).ravel()
        logits[:6]=np.where(tasks[:6,6]>.5,logits[:6],-np.inf)
        p=np.exp(logits-logits.max())
        k=rng.choice(7,p=p/p.sum())
        obs=flight_input(x,tasks[k])
        raw=rng.normal(np.tanh(net.forward('flight',obs)),SIGMA).astype(np.float32)
        action=np.zeros(10,np.float32)
        action[k]=1
        action[7:]=raw.clip(-1,1)
        nx,r,term,trunc,info=env.step(action)
        rows.append((x,tasks,k,obs,raw,r))
        x=nx
        if term or trunc:
            break
    env.close()
    return tuple(np.asarray(a) for a in zip(*rows))

def fit(args):
    import torch as t
    from train import mlp
    from export_policy import load,export
    from evaluate_local import public_seeds
    t.manual_seed(956)
    rng=np.random.default_rng(956)
    route,flight=load(args.flight)
    critic=mlp(112,1)
    opt=t.optim.Adam([{'params':route.parameters(),'lr':.0004},
                      {'params':flight.parameters(),'lr':.00012},
                      {'params':critic.parameters(),'lr':.001}])
    maps=public_seeds('train')
    order=np.stack([rng.permutation(25)+i*25 for i in range(3)],1)
    out=Path(args.out)
    with ProcessPoolExecutor(args.workers) as pool:
        for iteration in range(args.rounds):
            weights=export(route,flight,out/f'policy{iteration}')
            ids=order[(np.arange(5)+5*iteration)%25].ravel()
            jobs=[(weights,*maps[i],int(rng.integers(2**31))) for i in ids]
            eps=list(pool.map(episode,jobs))
            print(iteration,[(job[1],round(-ep[-1].sum().item(),4)) for job,ep in zip(jobs,eps)],flush=True)
            x,tasks,k,obs,raw,r=[t.as_tensor(np.concatenate(a)) for a in zip(*eps)]
            def logprob():
                logits=route(tasks).squeeze(-1)
                mask=t.cat((tasks[:,:6,6]>.5,t.ones((len(x),1),dtype=t.bool)),1)
                cat=t.distributions.Categorical(logits=logits.masked_fill(~mask,-1e9))
                mu=flight(obs).tanh()
                return cat.log_prob(k.long())+t.distributions.Normal(mu,SIGMA).log_prob(raw).sum(1)
            with t.no_grad():
                old=logprob()
                v=critic(x).flatten()
                adv=t.zeros_like(v)
                end=0
                for ep in eps:
                    start=end
                    end+=len(ep[0])
                    last=nxt=0.
                    for i in reversed(range(start,end)):
                        last=r[i]+.998*(nxt+.97*last)-v[i]
                        adv[i]=last
                        nxt=v[i]
                target=v+adv
                adv=(adv-adv.mean())/(adv.std()+1e-7)
            for _ in range(4):
                ratio=(logprob()-old).exp()
                loss=-t.minimum(adv*ratio,adv*ratio.clamp(.8,1.2)).mean()
                loss+=.5*(target-critic(x).flatten()).square().mean()
                opt.zero_grad()
                loss.backward()
                for m in [route,flight,critic]:
                    t.nn.utils.clip_grad_norm_(m.parameters(),.5)
                opt.step()
            export(route,flight,out/f'policy{iteration+1}')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--flight',default='runs/flight180.pt')
    p.add_argument('--out',default='runs')
    fit(p.parse_args())
