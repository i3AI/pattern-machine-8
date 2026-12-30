"""Represent an encounter by the effects of a command and their inverse prediction."""
import numpy as np
from pm8.retention import Moments,features,retain,lookup,previous

def transpose(x):
    return x.swapaxes(-1,-2)

def regress(x,y):
    return np.linalg.solve(transpose(x)@x+np.eye(x.shape[-1]),transpose(x)@y)

def maps(u,y):
    forward=regress(u,y)
    backward=regress(y,u)
    cross=transpose(u)@np.roll(y,1,axis=-2)
    late=np.linalg.solve(transpose(u)@u+np.eye(6),cross)@np.linalg.solve(transpose(y)@y+np.eye(6),transpose(cross))
    return np.stack([forward@backward,forward,forward@transpose(forward),transpose(y)@y,transpose(u)@u,late],axis=1)

def normalize(x):
    return x/np.linalg.norm(x,axis=(-2,-1),keepdims=True)

def compare(u,y,other):
    code=normalize(maps(u,y))
    # Last contact is the query. Only the broken branch can read the substitute.
    normal=(code[:,:,:-1]*code[:,:, -1:]).sum((-2,-1))
    m=u[:,-1]
    broken=normalize(regress(m,other)@regress(other,m))
    extra=(code[:,0,:-1]*broken[:,None]).sum((-2,-1))
    return np.concatenate([normal,extra[:,None]],axis=1)

def choose(basis,candidates):
    expected=np.einsum('bmi,bji->bmj',basis,candidates)
    return expected.argmax(2),expected.max(2)

def teach(chosen_x,payoff,winners,slots):
    gain=payoff**2-(payoff-chosen_x)**2
    credit=(slots==winners[...,None])*gain[...,None]
    credit[:,7]=slots[:,7]==winners[:,7,None]
    return credit
