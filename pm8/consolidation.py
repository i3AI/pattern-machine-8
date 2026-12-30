"""Bounded retention of predictive contributions or local packet histories."""
from collections import deque
from itertools import combinations
import numpy as np
from pm8.connections import history
from pm8.repertoire import PACKET, Repertoire, errors, previous
from pm8.unit import bias, taps


def benefit(losses, group, replay=False):
    # Evidence from earlier packets chooses. Only the following packets count.
    stride=2 if replay else 1
    decision=previous(losses,group)[:-1:stride]
    cost=sum(losses[k][1::stride][decision==k].sum() for k in (-1,*group))
    return 1-cost/losses[-1][1::stride].sum()


class Consolidation(Repertoire):
    def __init__(self,rule):
        super().__init__(2)
        self.rule=rule
        self.trace={}

    def retain(self,losses,live,history_losses=None):
        available=(*self.ids,live)
        sets=[g for size in range(3) for g in combinations(available,size)]
        current={g:benefit(losses,g) for g in sets}
        def rank(g):
            value=current[g]
            if self.rule=='trace':
                value+=.5*sum(self.trace.get(k,0.) for k in g)
            if self.rule=='replay' and history_losses is not None:
                value=.5*(value+benefit(history_losses,g,True))
            score=value-.03*len(set(self.ids)^set(g))
            age=max((k for k in g if k!=live),default=-1) if self.rule=='age' else 0
            return score,g==self.ids,age
        self.ids=max(sets,key=rank)
        if self.rule=='trace':
            self.trace={k:(7*self.trace.get(k,0.)+
                         max(0.,current[self.ids]-current[tuple(v for v in self.ids if v!=k)]))/8
                        for k in self.ids}
        self.next=int(previous(losses,self.ids)[-1])


class Journal:
    """Aligned slices. Senders keep their own raw readings, the listener keeps y."""
    def __init__(self):
        self.entries=deque(maxlen=16)

    def append(self,x,y,starts):
        ix=starts[:,None]+np.arange(-5,2*PACKET)
        self.entries.append((x[:,ix].copy(),y[starts[:,None]+np.arange(-5,2*PACKET+1)].copy()))

    def evaluate(self,live,routes):
        if not self.entries:
            return None
        count=len(self.entries)*4
        def indices(width):
            return (np.arange(count)[:,None]*width+5+np.arange(2*PACKET)).ravel()
        a=np.concatenate([v[0] for v in self.entries],axis=1).reshape(2,-1,2)
        b=np.concatenate([v[1] for v in self.entries],axis=0).reshape(-1,2)
        local=[history(stream,indices(2*PACKET+5)) for stream in a]
        iy=indices(2*PACKET+6)
        ctx=bias(taps(b,iy))
        target=b[iy+1]
        result={-1:errors(ctx @ live.base,target)}
        for k,v in routes.items():
            result[k]=errors(v.predict(local,ctx)[0],target)
        return result
