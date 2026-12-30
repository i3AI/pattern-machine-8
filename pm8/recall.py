"""Local event prediction with a finite associative memory of past errors."""
from collections import deque
import numpy as np
from pm8.message import Message
from pm8.unit import bias,features,quant,ridge

BLOCK=509
KEYS=('error','raw','difference','fixed')
NAMES=KEYS+('late','projection','original','copy','local')


def detect(x,calibration=2048):
    step=np.linalg.norm(np.diff(x,axis=0),axis=1)
    cutoff=4*np.median(step[:calibration-1])
    times=[]
    for t in np.flatnonzero(step>cutoff)+1:
        if t>=calibration and t+1<len(x) and (not times or t>times[-1]):
            times.append(t+1)
    return np.array(times),cutoff


def addresses(query,keys):
    # Integer squared distances on the six-bit lattice. Index breaks ties exactly.
    keys=np.rint((keys+3)*10.5)
    query=np.rint((query+3)*10.5)
    cost=(keys*keys).sum(1)-2*query@keys.T
    cost+=np.arange(len(keys))/len(keys)
    return np.argpartition(cost,4,axis=1)[:,:5]


def windows(x,i,n):
    return x[np.maximum(i[:,None]-np.arange(n),0)].reshape(len(i),-1)


class Recall:
    def __init__(self):
        self.archive=deque(maxlen=4)
        self.readers=deque(maxlen=4)
        self.short=None
        self.first=None
        self.projection=Message()
        self.heads=None

    def refit(self,position,key,errors,ids,local,signals,stage):
        self.short=ridge(bias(position[:-1]),position[1:])
        if stage<1:
            return
        self.archive.append((*[k[:-1] for k in key],errors[1:],ids[:-1]))
        *self.keys,self.values,self.origins=(np.concatenate(v) for v in zip(*self.archive))
        self.projection.update(features(self.keys[1]),self.values)
        if stage<2:
            return
        self.readers.append((local[:-1],signals[:-1],position[1:]))
        context,messages,target=(np.concatenate(v) for v in zip(*self.readers))
        self.heads=[ridge(bias(np.column_stack((context,m))),target)
                    for m in messages.transpose(1,0,2)]
        self.base=ridge(bias(context),target)
        if self.first is None:
            self.first=self.heads[0]

    def retrieve(self,key):
        choices=np.stack([addresses(q,k) for q,k in zip(key,self.keys)],axis=1)
        return quant(self.values[choices].mean(2)),self.origins[choices]

    def process(self,x,times,train_end):
        z=x[times]
        ids=np.arange(len(z))
        d=z.shape[1]
        stop=(times<train_end).sum()//BLOCK*BLOCK
        error=np.zeros_like(z)
        prediction=np.zeros((len(z),len(NAMES),d))
        sent=np.zeros((len(z),6,d))
        neighbors=np.full((len(z),len(KEYS),5),-1,dtype=np.int32)
        issued=np.zeros_like(z)
        for stage,start in enumerate(range(0,len(z),BLOCK)):
            i=ids[start:start+BLOCK]
            if stage:
                issued[i]=bias(z[i])@self.short
                error[i]=quant((z[i]-issued[i-1])/8)
            tapped=x[times[i,None]-8*np.arange(6)]
            key=(windows(error,i,5),windows(quant(z/8),i,6),
                 windows(quant(np.diff(z,axis=0,prepend=z[:1])/8),i,5),
                 quant((tapped-z[i,None])/8).reshape(len(i),-1))
            context=windows(z,i,2)
            if stage>=2:
                sent[i,:4],neighbors[i]=self.retrieve(key)
                sent[i,4]=sent[i-1,0]
                sent[i,5]=self.projection.emit(features(key[1]))
            if stage>=3:
                for j,w in enumerate([*self.heads,self.first]):
                    message=sent[i,j if j<6 else 0]
                    prediction[i,j]=bias(np.column_stack((context,message)))@w
                prediction[i,-2]=z[i]
                prediction[i,-1]=bias(context)@self.base
            if start<stop:
                self.refit(z[i],key,error[i],i,context,sent[i],stage)
        return dict(stop=stop,issued=issued,error=error,pred=prediction,neighbors=neighbors,
                    sent=sent,heads=np.stack([*self.heads,self.first]),base=self.base,
                    projection_mu=self.projection.transform[0],projection_map=self.projection.transform[1])
