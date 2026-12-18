"""Deterministic NumPy forward pass of two neural policy heads."""
import numpy as np

def tokens(x):
    # The six official task rows plus one empty token for HOLD.
    return np.vstack((x[43:109].reshape(6,11), np.zeros((1,11),np.float32)))

def flight_input(x,task):
    # Only slice and center public observation channels, as in training.
    return np.concatenate((x[:32]-1,x[[32,34,35]],task[:4],x[109:]))

class Policy:
    def __init__(self,params):
        self.params=params

    def forward(self,prefix,x):
        for layer in ('0','2','4'):
            key=prefix+'.'+layer
            x=x @ self.params[key+'.weight'].T + self.params[key+'.bias']
            if layer!='4':
                x=np.tanh(x)
        return x

    def __call__(self,x):
        tasks=tokens(x)
        logits=self.forward('route',tasks).ravel()
        # Same pending-task mask used by the official V2 interface.
        logits[:6]=np.where(tasks[:6,6]>.5,logits[:6],-np.inf)
        slot=logits.argmax()
        command=np.tanh(self.forward('flight',flight_input(x,tasks[slot])))
        action=np.zeros(10,np.float32)
        action[slot]=1
        action[7:]=command
        return action
