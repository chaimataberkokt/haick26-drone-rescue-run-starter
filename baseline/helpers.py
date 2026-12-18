"""CPU inference for a CNN-GRU policy with trainable linear skip connections."""
import numpy as np

TEMP = .06
STD = np.array([.065,.045,.055],np.float32)

def inputs(x,h):
    t=x[43:109].reshape(6,11)
    drain=1-x[36]
    damage=x[38:42].sum()
    scores=np.column_stack((t[:,[2,4,5,7,0,8,10]], t[:,5]*drain,t[:,5]*damage))
    r=(1-x[:32])**2
    front,left,right=r[0],r[1],r[31]
    side=r[2:9].max()-r[24:31].max()
    near=max(front,left,right)
    state=.86*h+.14*np.array([near,side,x[110]],np.float32)
    old,lateral,steering=h
    # Feature rows for each possible target, including HOLD.
    theta=np.r_[np.arctan2(t[:,1],t[:,0]),0.]
    dist=np.r_[t[:,3],0.]
    common=np.array([1,front,drain,damage,old,r[9:24].max(),x[110],
                     left-right,side,lateral,steering,x[35],near],np.float32)
    flight=np.column_stack((theta,abs(theta),dist,np.broadcast_to(common,(7,13))))
    return scores,flight,state

ROUTE=[0,1,2,3,4,17,18,19,20]
SPEED=[6,7,8,9,21,22,23,24]
TURN=[10,11,12,13,25,26,27,28]
CLIMB=[14,15,16,29,30]
S=[3,1,4,2,5,6,7,8]
T=[0,9,10,4,11,7,12,13]
C=[3,14,4,15,5]

class Policy:
    def __init__(self,params):
        self.p=params
        self.reset()

    def reset(self):
        self.h=np.zeros(16,np.float32)
        self.hist=np.zeros(3,np.float32)

    def predict(self,x):
        p=self.p
        w=p['skip']
        route,features,self.hist=inputs(x,self.hist)
        windows=np.r_[x[31],x[:32],x[0]].reshape(-1)
        patches=windows[np.arange(0,32,2)[:,None]+np.arange(3)]
        conv=np.tanh(p['conv.weight'][:,0]@patches.T+p['conv.bias'][:,None])
        u=np.concatenate((conv.ravel(),x[32:43],x[109:]))
        gi=p['gru.weight_ih_l0']@u+p['gru.bias_ih_l0']
        gh=p['gru.weight_hh_l0']@self.h+p['gru.bias_hh_l0']
        gates=1/(1+np.exp(-np.clip(gi[:32]+gh[:32],-40,40)))
        new=np.tanh(gi[32:]+gates[:16]*gh[32:])
        self.h=new+gates[16:]*(self.h-new)
        correction=p['actor.weight']@self.h+p['actor.bias']
        score=route@w[ROUTE]+route@correction[:9]
        logits=np.append(np.where(x[49:109:11]>.5,score,-1e9),w[5]+correction[9])
        commands=np.stack((features[:,S]@w[SPEED],features[:,T]@w[TURN],
                           features[:,C]@w[CLIMB]),axis=-1)+correction[10:]
        return logits,commands.clip(-1,1)

    @staticmethod
    def encode(slot,cmd):
        out=np.zeros(10,np.float32)
        out[slot]=1
        out[7:]=np.clip(cmd,-1,1)
        return out

    def __call__(self,x):
        logits,cmd=self.predict(x)
        slot=logits.argmax()
        return self.encode(slot,cmd[slot])

    def sample(self,x):
        logits,cmd=self.predict(x)
        probs=np.exp((logits-logits.max())/TEMP)
        slot=np.random.choice(7,p=probs/probs.sum())
        raw=np.random.normal(cmd[slot],STD).astype(np.float32)
        return self.encode(slot,raw),raw
