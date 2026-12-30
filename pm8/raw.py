"""Direct comparison learners and causal sensor inputs for pm8.partial."""
import numpy as np
from pm8.affiliation import dot,update


class History:
    def __init__(self,n):
        self.i=np.arange(n)
        self.last=np.zeros((n,12))
        self.total=self.last.copy()
        self.count=self.last.copy()
        self.ref=np.zeros((n,64))
        self.wide=self.ref.copy()
        self.weights=[np.zeros((n,8,d)) for d in (32,64,64)]

    def input(self):
        return np.stack([np.ones_like(self.last),self.last],2)

    def features(self):
        return self.ref[:,:32],self.ref,self.wide

    def predict(self,local,idx):
        p=[self.last[:,idx],self.total[:,idx]/np.maximum(self.count[:,idx],1.)]
        for w,x in zip(self.weights,self.features()):
            p.append(local+dot(w,x[:,None]))
        return np.stack(p,axis=1)

    def observe(self,past,end,outcome,ref,value,all_b):
        i=self.i
        col=end-4*(end>=8)
        for j,(w,x) in enumerate(zip(self.weights,self.features())):
            w[i,col]=update(w[i,col],x,outcome-past[i,2+j,col])
        for k,v in [(end,outcome),(ref,value)]:
            self.last[i,k]=v
            self.total[i,k]+=v
            self.count[i,k]+=1
        self.ref[:,4:]=self.ref[:,:-4].copy()
        self.ref[:,:4]=0
        self.ref[i,ref-4]=value
        self.wide[:,4:]=self.wide[:,:-4].copy()
        self.wide[:,:4]=all_b
