"""A predictive contact that only measures the sum of realized levels."""
import numpy as np
from pm8.substitute import Bank

def products(z,commands):
    return (z[...,None]*commands[...,None,:]).reshape(*z.shape[:-1],-1)

def contributions(z,weights):
    return z@weights[:,1:].reshape(len(z),z.shape[-1],-1)

class Consumer:
    def __init__(self,count,width,motors):
        self.total=Bank(count,width*motors,1)
        self.reverse=Bank(count,motors,width)
        self.waiting=None

    def predict(self,early,complete):
        return (contributions(early,self.total.w),contributions(complete,self.total.w))

    def finish(self,complete,commands,delivered,training=None):
        # Outcomes for the preceding block arrive only at the end of this one.
        if training is not None:
            effects,target=training
            self.reverse.observe(effects,target)
        if self.waiting is not None:
            self.total.observe(products(*self.waiting),delivered)
        self.waiting=(complete,commands)

