"""Collect V2 demonstrations and train the recurrent imitation policy."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
"""Learned linear heads with recurrent sensor features."""
import numpy as np

class Teacher:
    def __init__(self, weights):
        self.w = weights
        self.reset()

    def reset(self):
        self.history = np.zeros(3)

    def __call__(self, x):
        t = x[43:109].reshape(6, 11)
        w = self.w
        drain = 1 - x[36]
        damage = x[38:42].sum()
        scores = t[:, [2,4,5,7,0]] @ w[:5]
        scores += t[:,8]*w[17] + t[:,10]*w[18] + t[:,5]*(drain*w[19] + damage*w[20])
        logits = np.append(np.where(t[:,6] > .5, scores, -np.inf), w[5])
        slot = logits.argmax()
        task = np.vstack((t, np.zeros(11)))[slot]
        angle = np.arctan2(task[1], task[0])
        rays = (1 - x[:32])**2
        front, left, right = rays[0], rays[1], rays[-1]
        side = rays[2:9].max() - rays[24:31].max()
        rear = rays[9:24].max()
        near = max(front, left, right)
        old, lateral, steering = self.history
        self.history = .86*self.history + .14*np.array([near, side, x[110]])
        a,b,c,d,e,f,g,h,i,j,k = w[6:17]
        speed = (a + b*abs(angle) + c*front + d*task[3] +
                 w[21]*drain + w[22]*damage + w[23]*old + w[24]*rear)
        turn = (e*angle + f*x[110] + g*(left-right) + h*front +
                w[25]*side + w[26]*old + w[27]*lateral + w[28]*steering)
        climb = i + j*x[35] + k*front + w[29]*near + w[30]*drain
        out = np.zeros(10, np.float32)
        out[slot] = 1
        out[7:] = np.clip([speed, turn, climb], -1, 1)
        return out

START = [-3.070823327501093, 0.45421411078661883, 0.6688451071556734, 1.4670418410533799, 0.3104680440670178, -3.5031488291694344, 0.41210752719747135, -0.7070210859667811, 1.471554901365789, 0.4326141614640588, 0.4461018297005823, 0.6652195884647649, -2.470348913305169, 0.7237353604724917, 2.462585641433454, -0.15032831292954527, -0.25692119973093375, 0.011128216650574018, -0.01631358707069239, 0.09030523745136435, -0.024324443446806954, 0.023509733735584456, -0.021634122077904726, 0.050632545243936594, -0.006219018363518858, -0.2970610323080053, 0.11709850633638996, 0.03407729665108082, -0.017642741264376385, -0.018283797886125976, -0.014259636668593218]

def rollout(seed, diff, policy, sample=False):
    from rescue_run.env.gym_training_v2 import DroneRescueTrainingV2Env
    env=DroneRescueTrainingV2Env(split="train")
    x,_=env.reset(seed=seed,options={"map_seed":seed,"difficulty":diff})
    rows=[]
    for _ in range(1210):
        if sample:
            action, raw=policy.sample(x)
        else:
            action=policy(x)
            raw=action[7:]
        nxt,r,done,truncated,_=env.step(action)
        rows.append((x,action[:7].argmax(),raw,r))
        if done or truncated:
            break
        x=nxt
    env.close()
    return tuple(np.asarray(c) for c in zip(*rows))

def demo(pair):
    seed,diff=pair
    data=rollout(seed,diff,Teacher(np.asarray(START)))
    np.savez(f'runs/demo{seed}.npz',**dict(zip(('x','slot','command','reward'),data)))
    return seed,len(data[0])

def collect(workers):
    from evaluate_local import public_seeds
    Path('runs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(demo,public_seeds('train')[::3]):
            print(result,flush=True)

from baseline.helpers import inputs, ROUTE, SPEED, TURN, CLIMB, S, T, C, TEMP, STD
from export_policy import export

def batch(episodes):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    rows=[]
    for x,slot,cmd,r in episodes:
        h=np.zeros(3,np.float32)
        routes,flight=[],[]
        for obs,k in zip(x,slot):
            route,ft,h=inputs(obs,h)
            routes.append(route)
            flight.append(ft[k])
        rows.append((x,slot,cmd,r,np.array(routes),np.array(flight),np.ones(len(x))))
    return [pad_sequence([torch.as_tensor(i,dtype=torch.long if j==1 else torch.float32)
            for i in items],batch_first=True) for j,items in enumerate(zip(*rows))]

def network():
    import torch
    from torch import nn
    import torch.nn.functional as F
    torch.set_num_threads(2)
    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv=nn.Conv1d(1,4,3,stride=2)
            self.gru=nn.GRU(78,16,batch_first=True)
            self.actor=nn.Linear(16,13)
            self.critic=nn.Linear(16,1)
            nn.init.normal_(self.actor.weight,std=.009)
            nn.init.zeros_(self.actor.bias)
            self.skip=nn.Parameter(torch.tensor(START,dtype=torch.float32))
            # Move saturated climb to the edge of the clip range before imitation.
            self.skip.data[14]=1.12

        def forward(self,data):
            x,slot,cmd,reward,route,ft,valid=data
            b,n,_=x.shape
            rays=F.pad(x[:,:,:32].reshape(b*n,1,32),(1,1),mode='circular')
            conv=self.conv(rays).tanh().reshape(b,n,64)
            u=torch.cat((conv,x[:,:,32:43],x[:,:,109:]),-1)
            h,_=self.gru(u)
            y=self.actor(h)
            w=self.skip
            score=(route*(w[ROUTE]+y[:,:,:9]).unsqueeze(2)).sum(-1)
            score=score.masked_fill(x[:,:,49:109:11]<.5,-1e9)
            logits=torch.cat((score,w[5]+y[:,:,9:10]),-1)
            mean=torch.stack((ft[:,:,S]@w[SPEED],ft[:,:,T]@w[TURN],ft[:,:,C]@w[CLIMB]),-1)
            return logits,(mean+y[:,:,10:]).clamp(-1,1),self.critic(h).squeeze(-1)
    return ActorCritic()

def imitate(epochs):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(73)
    model=network()
    episodes=[]
    for path in sorted(Path('runs').glob('demo*.npz')):
        with np.load(path) as z:
            episodes.append(tuple(z[k] for k in ('x','slot','command','reward')))
    if not episodes:
        raise RuntimeError('Collect training demonstrations first')
    data=batch(episodes)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    x,slot,cmd,reward,route,features,valid=data
    mask=valid.bool()
    for epoch in range(epochs):
        logits,mean,v=model(data)
        loss=F.cross_entropy(logits[mask]/.025,slot[mask])+40*F.mse_loss(mean[mask],cmd[mask])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(epoch,loss.item(),flush=True)
    export(model,'runs/imitation')
    torch.save(model.state_dict(),'runs/imitation.pt')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=7)
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--epochs',type=int,default=12)
    args=p.parse_args()
    if not args.reuse:
        collect(args.workers)
    imitate(args.epochs)
