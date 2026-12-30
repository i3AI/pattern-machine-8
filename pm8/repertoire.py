"""A bounded set of immutable, locally evaluated sender and reader versions."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from pm8.adoption import Reader, combine, emit
from pm8.credit import condition, learn
from pm8.unit import quant, ridge

PACKET=32


@dataclass(frozen=True)
class Route:
    lower: tuple
    base: np.ndarray
    reader: Reader | None = None

    def predict(self,x,context):
        z=[emit(a,p) for a,p in zip(x,self.lower)]
        pred=context @ self.base
        if self.reader is not None:
            pred=pred+self.reader.predict(combine(z))
        return pred,z

    def refit(self,x,context,z,target):
        residual=target-context @ self.base
        teacher=quant(residual/np.sqrt((residual**2).mean(0)))
        pair=tuple(learn(a,np.column_stack((teacher,condition(teacher,z[1-j]))),self.lower[j])
                   for j,a in enumerate(x))
        return Route(pair,ridge(context,target),Reader.fit(combine(z),teacher,residual))


def errors(pred,target):
    return ((pred-target)**2).reshape(-1,PACKET,2).mean((1,2))


def previous(losses,ids):
    keys=np.array([-1,*ids])
    array=np.stack([losses[k] for k in keys])
    return keys[array.argmin(0)]


class Repertoire:
    """IDs are handles into immutable local storage, never context labels."""
    def __init__(self,capacity):
        self.capacity=capacity
        self.ids=()
        self.next=-1

    def select(self,losses,live):
        following=previous(losses,(*self.ids,live))
        return np.r_[self.next,following[:-1]]

    def retain(self,losses,live):
        incumbent=self.ids
        best=-np.inf
        available=(*incumbent,live)
        for size in range(min(len(available),self.capacity)+1):
            for ids in combinations(available,size):
                choice=previous(losses,ids)[:-1]
                error=sum(losses[k][1:][choice==k].sum() for k in (-1,*ids))
                penalty=.03*len(set(ids)^set(incumbent))
                score=1-error/losses[-1][1:].sum()-penalty
                if score>best or (score==best and ids==incumbent):
                    self.ids=ids
                    best=score
        self.next=int(previous(losses,self.ids)[-1])
