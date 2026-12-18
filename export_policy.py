"""Train dispatch by REINFORCE on randomized six-stop tours. Export both actors."""
from train import t,mlp
from pathlib import Path
import numpy as np
import json

def dispatch(steps=900,b=384):
    t.manual_seed(829)
    model=mlp(11,1)
    opt=t.optim.Adam(model.parameters(),lr=.004)
    rows=t.arange(b)
    for i in range(steps):
        coords=t.rand(b,6,2)*t.tensor([220.,160.])
        pos=t.rand(b,2)*t.tensor([220.,160.])
        priority=t.randint(1,6,(b,6))/5.
        mandatory=t.zeros_like(priority)
        mandatory.scatter_(1,t.rand_like(priority).argsort(1)[:,:2],1.)
        yaw=2*t.pi*t.rand(b,1)
        remaining=t.ones_like(priority)
        time=t.zeros(b)
        logps,rewards=[],[]
        active=t.zeros_like(priority)
        for j in range(6 if i<450 else 14):
            dx,dy=(coords-pos[:,None]).unbind(2)
            d=t.hypot(dx,dy)
            a=t.atan2(dy,dx)-yaw
            tokens=t.stack([a.cos(),a.sin(),(d/250).clamp_max(1),(d/30).clamp_max(1),
                            priority,mandatory,remaining,active,
                            t.rand_like(d),t.rand_like(d)*.15,t.rand_like(d)],2)
            tokens=t.cat([tokens,t.zeros(b,1,11)],1)
            scores=model(tokens).squeeze(-1)
            valid=t.cat([remaining,t.ones(b,1)],1).bool()
            dist=t.distributions.Categorical(logits=scores.masked_fill(~valid,-1e9))
            slot=dist.sample()
            logps.append(dist.log_prob(slot))
            move=slot<6
            k=slot.clamp_max(5)
            # Progressively allow new decisions during a leg of the tour.
            budget=t.full_like(time,400.) if i<450 else 20+65*t.rand(b)
            travel=t.minimum(d[rows,k],budget)
            arrived=move & (d[rows,k]<=budget)
            dt=t.where(move,travel/10+1,5.)*(remaining.sum(1)>0)
            time+=dt
            rewards.append(-dt*.04+arrived*priority[rows,k]*(1+mandatory[rows,k])*(1-time/120))
            remaining[rows,k]*=(~arrived).float()
            active=t.zeros_like(priority)
            active[rows,k]=(move & ~arrived).float()
            yaw=t.where(move[:,None],t.atan2(dy[rows,k],dx[rows,k])[:,None],yaw)
            fraction=(travel/d[rows,k].clamp_min(1e-6))[:,None]
            pos=t.where(move[:,None],pos+fraction*(coords[rows,k]-pos),pos)
        rewards[-1]-=(remaining*(1+mandatory)).sum(1)
        ret=0
        loss=0
        for lp,r in reversed(list(zip(logps,rewards))):
            ret=r+.98*ret
            loss-=((ret-ret.mean())*lp).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (i+1)%100==0: print('dispatch',i+1,ret.mean().item(),flush=True)
    t.save(model.state_dict(),'runs/dispatch.pt')

def load(flight):
    route,control=mlp(11,1),mlp(42,3)
    for m,path in [(route,'runs/dispatch.pt'),(control,flight)]:
        m.load_state_dict(t.load(path,map_location='cpu',weights_only=True))
    return route,control

def export(route,control,dest):
    dest=Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    params={prefix+key:v.detach().numpy() for prefix,model in [('route.',route),('flight.',control)] for key,v in model.state_dict().items()}
    with (dest/'model.bin').open('wb') as f:
        np.savez(f,**params)
    cfg={'architecture':'two-mlp-policy-gradient','shapes':{k:list(v.shape) for k,v in params.items()}}
    (dest/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    return params

if __name__=='__main__':
    Path('runs').mkdir(exist_ok=True)
    dispatch()
