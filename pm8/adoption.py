"""Choose a predictive connection by prospective performance on live messages."""
from dataclasses import dataclass
import numpy as np
from pm8.credit import condition,learn
from pm8.unit import bias,code,features,quant,ridge


def emit(x,p):
    return quant(code(x,p))


def combine(messages):
    return features(np.column_stack(messages))


def refit(lower_inputs,messages,error,reference):
    return [learn(x,condition(error,messages[1-j]),None if reference is None else reference[j])
            for j,x in enumerate(lower_inputs)]


@dataclass
class Reader:
    projection: tuple
    head: np.ndarray

    def predict(self,joint):
        return bias(emit(joint,self.projection)) @ self.head

    @classmethod
    def fit(cls,joint,teacher,residual):
        cut=len(joint)*3//4
        p=learn(joint[:cut],teacher[:cut])
        return cls(p,ridge(bias(emit(joint[cut:],p)),residual[cut:]))


class Connection:
    """Per-block state. The only signal back beyond teaching is first acceptance."""
    def __init__(self,rule,initial):
        self.rule=rule
        self.lower=initial
        self.anchor=None
        self.active=self.trial=self.first=self.base=None
        self.accepted=0

    def update(self,x,z,joint,teacher,residual,base,live_gain,trial_gain):
        if self.rule=='lock' and self.first is not None:
            return
        if self.rule!='latest':
            if live_gain<0:
                self.active=None
            if self.trial is not None and trial_gain>.06 and trial_gain>live_gain+.03:
                self.active=self.trial
                self.accepted+=1
                if self.first is None:
                    self.first=self.active
                    self.base=base
                    if self.rule in ('lock','anchor'):
                        self.anchor=self.lower
        if self.rule=='lock' and self.first is not None:
            self.trial=None
            return
        self.trial=Reader.fit(joint,teacher,residual)
        if self.rule=='latest':
            self.active=self.trial
        self.lower=refit(x,z,teacher,self.anchor or self.lower)


class Staged:
    """External handoff, used as a comparison only."""
    def __init__(self,initial,start):
        self.start=start
        self.lower=initial
        self.active=self.first=self.trial=None
        self.anchor=None

    def update(self,i,x,z,joint,teacher,residual):
        age=i-self.start
        if age<0:
            return
        if age==5:
            self.anchor=self.lower
            self.p=learn(joint,teacher)
        elif age==6:
            self.active=Reader(self.p,ridge(bias(emit(joint,self.p)),residual))
        else:
            self.lower=refit(x,z,teacher,self.anchor)
