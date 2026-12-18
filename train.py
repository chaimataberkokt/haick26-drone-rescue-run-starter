"""Randomly initialized PPO on a batched, goal-conditioned flight MDP."""
import torch as t
from torch import nn
from pathlib import Path
import argparse
t.set_num_threads(1)

def mlp(n,m):
    return nn.Sequential(nn.Linear(n,48), nn.Tanh(), nn.Linear(48,32), nn.Tanh(), nn.Linear(32,m))

class Flights:
    """Parallel randomized approaches with randomized obstacle groups. Training only."""
    def __init__(self,n):
        self.n=n
        self.rays=t.arange(32)*t.pi/16
        self.state=t.zeros(n,14)
        self.obsdata=t.zeros(n,3,4)
        self.reset(t.ones(n,dtype=t.bool))

    def reset(self,mask):
        n=int(mask.sum())
        rand=lambda:t.rand(n)
        distance=14+115*rand()
        z=5+20*rand()*(rand()<.35)
        init=t.zeros(n,14)
        init[:,0]=distance
        init[:,2]=(rand()-.5)*2*t.pi
        init[:,3]=12*rand()
        init[:,4]=z
        objs=t.rand(n,3,4)
        objs[:,:,0]=distance[:,None]*(.16+.68*objs[:,:,0])
        objs[:,:,1]=(objs[:,:,1]-.5)*24
        objs[:,:,2]=4+objs[:,:,2]*26
        objs[:,:,3]=1.6+objs[:,:,3]*4
        self.obsdata[mask]=objs
        self.state[mask]=init

    def obs(self):
        x,y,yaw,v,z,w,vz,ox,oy,height,age,*prev=self.state.T
        a=yaw[:,None]+self.rays
        p,q=a.cos(),a.sin()
        ox,oy,height,radius=self.obsdata.unbind(2)
        p,q=p[:,None],q[:,None]
        along=ox[:,:,None]*p+oy[:,:,None]*q
        disc=radius[:,:,None].square()-(oy[:,:,None]*p-ox[:,:,None]*q).square()
        d=along-disc.clamp_min(0).sqrt()
        lidar=t.where((disc>0)&(d>0)&(z[:,None]<height)[:,:,None],(d/30).clamp_max(1),1).amin(1)
        dist=t.hypot(x,y)
        angle=t.atan2(y,x)-yaw
        return t.cat((lidar-1,t.stack([v/12,vz/3,((z-5)/5).clamp(-1,1),
             angle.cos(),angle.sin(),(dist/250).clamp_max(1),(dist/30).clamp_max(1),*prev],1)),1)

    def step(self,cmd):
        x,y,yaw,v,z,w,vz,ox,oy,height,age,*prev=self.state.T
        before=t.hypot(x,y)
        speed,turn,climb=cmd.T
        for _ in range(2):
            v.add_((6*(speed+1)-v).clamp(-.2,.2))
            w.add_((turn*t.pi/2-w)/6)
            vz.add_((3*climb-vz)/6)
            yaw.add_(.05*w)
            dx=.05*v*yaw.cos()
            dy=.05*v*yaw.sin()
            x.sub_(dx); y.sub_(dy); self.obsdata[:,:,0].sub_(dx[:,None]); self.obsdata[:,:,1].sub_(dy[:,None])
            z.add_(.05*vz).clamp_(0,25)
            vz.masked_fill_((z>=25)|(z<=0),0)
        self.state[:,11:]=cmd
        age.add_(1)
        after=t.hypot(x,y)
        success=after<5
        ox,oy,height,radius=self.obsdata.unbind(2)
        clearance=t.maximum(t.hypot(ox,oy)-radius,z[:,None]-height).amin(1)
        crash=clearance<.5
        done=success|crash|(age>=160)
        reward=(before-after)*.12-.018+success*4.-crash*7.-.045*(v/12).square()-.10*t.exp(-clearance.clamp_min(0)/2)
        self.reset(done)
        return reward,done

def train(rounds,n):
    t.manual_seed(211)
    env=Flights(n)
    actor=mlp(42,3)
    critic=mlp(42,1)
    opt=t.optim.Adam([*actor.parameters(),*critic.parameters()],lr=.002)
    for i in range(rounds):
        buf=[]
        sigma=max(.15,.48-i*.001)
        with t.no_grad():
            for _ in range(64):
                x=env.obs()
                mu=actor(x).tanh()
                u=mu+t.randn_like(mu)*sigma
                r,end=env.step(u.clamp(-1,1))
                buf.append((x,u,mu,critic(x).flatten(),r,end))
            x,u,old,v,r,end=map(t.stack,zip(*buf))
            nxt=critic(env.obs()).flatten()
            adv=t.zeros_like(r)
            last=0
            for j in reversed(range(len(buf))):
                live=(~end[j]).float()
                last=r[j]+.99*live*(nxt+.95*last)-v[j]
                adv[j]=last
                nxt=v[j]
            target=(v+adv).flatten()
            advantage=((adv-adv.mean())/(adv.std()+1e-6)).flatten()
            x,u,old=[a.flatten(0,1) for a in (x,u,old)]
        for _ in range(4):
            for idx in t.randperm(len(x)).split(2048):
                pred=actor(x[idx]).tanh()
                ratio=(((u[idx]-old[idx])**2-(u[idx]-pred)**2).sum(1)/(2*sigma**2)).exp()
                a=advantage[idx]
                loss=-t.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()
                loss+=.5*(critic(x[idx]).flatten()-target[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(),.5)
                opt.step()
        if (i+1)%10==0 or i+1==rounds:
            print(i+1,'goal',int((r>1).sum()),'crash',int((r<-1).sum()),'end',int(end.sum()),'reward',round(float(r.mean()),4),flush=True)
            t.save(actor.state_dict(),f'runs/flight{i+1}.pt')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--rounds',type=int,default=180)
    p.add_argument('--batch',type=int,default=256)
    args=p.parse_args()
    Path('runs').mkdir(exist_ok=True)
    train(args.rounds,args.batch)
