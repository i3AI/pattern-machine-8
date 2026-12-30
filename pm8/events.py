"""Local event timing, held downward messages and conditional readers."""
from collections import deque
import numpy as np
from pm8.message import Message
from pm8.unit import bias, features, quant, ridge


def steps(x):
    return np.linalg.norm(np.diff(x,axis=0),axis=1)


class Source:
    def __init__(self):
        self.encoder=Message()
        self.last=None

    def fit(self,x):
        self.encoder.update(x[:-1],x[1:])
        d=steps(self.encoder.emit(x))
        self.threshold=4*np.median(d)
        self.raw=np.quantile(steps(x),1-(d>self.threshold).mean())

    def emit(self,x):
        z=self.encoder.emit(x)
        previous_x,previous_z=self.last or (x[0],z[0])
        trigger=steps(np.vstack((previous_z,z)))>self.threshold
        raw=steps(np.vstack((previous_x,x)))>self.raw
        if self.last is None:
            trigger[0]=raw[0]=True
        self.last=x[-1].copy(),z[-1].copy()
        return z,trigger,raw


class Slow:
    """Arrival-time projection. Only the emitted coordinates and later teaching enter."""
    def __init__(self,stride=1):
        self.past=np.zeros((4*stride,2))
        self.stride=stride
        self.message=Message()
        self.held=np.zeros(2)
        self.late=np.zeros(2)
        self.history=deque(maxlen=4)

    def emit(self,z,pulse):
        arrivals=np.vstack((self.past,z[pulse]))
        ids=np.arange(len(self.past),len(arrivals))
        self.inputs=features(arrivals[ids[:,None]-self.stride*np.arange(5)].reshape(len(ids),10))
        self.past=arrivals[-len(self.past):].copy()
        idx=pulse.cumsum()
        signal=self.message.emit(self.inputs) if self.message.transform else np.zeros((len(ids),2))
        seq=np.vstack((self.late,self.held,signal))
        self.late,self.held=seq[-2:].copy()
        return seq[idx+1],seq[idx]

    def fit(self,observations):
        self.history.append((self.inputs,quant(observations)))
        self.message.update(*(np.vstack(b) for b in zip(*self.history)))


class Listener:
    def __init__(self):
        self.history=deque(maxlen=4)
        self.weights=None

    def forecast(self,local,pulse,message=None,weights=None):
        self.x=bias(local if message is None else np.column_stack((local,message)))
        self.pulse=pulse
        weights=self.weights if weights is None else weights
        pred=np.zeros((len(local),2))
        if weights is not None:
            for bit,w in enumerate(weights):
                mask=pulse==bit
                pred[mask]=self.x[mask]@w
        return pred

    def fit(self,outcomes):
        self.history.append((self.x,self.pulse,outcomes))
        x,b,y=(np.concatenate(a) for a in zip(*self.history))
        self.weights=tuple(ridge(x[b==j],y[b==j]) if (b==j).any() else np.zeros((x.shape[1],2))
                           for j in (0,1))
