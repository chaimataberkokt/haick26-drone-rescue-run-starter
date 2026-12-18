"""Learned linear heads with recurrent sensor features."""
import numpy as np

class Policy:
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
