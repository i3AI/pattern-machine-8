"""Enumerate the control symmetry in DESIGN.md without any model training."""
import itertools
import numpy as np

def verify():
    sign=(-1,1)
    for pol,cue,s,a in itertools.product(sign,repeat=4):
        for g in sign:
            success=0.
            for other,f in itertools.product(sign,repeat=2):
                mass=.5*(.9 if f==1 else .1)
                y=(g*s if a==cue else other)*pol*f
                success+=mass*(g==y)
            expected=(1+.8*pol*s)/2 if a==cue else .5
            np.testing.assert_allclose(success,expected)
    for pol,g in itertools.product(sign,repeat=2):
        for same in [True,False]:
            win=np.zeros(2)
            for x,f in itertools.product(sign,repeat=2):
                y=x if same else -x
                weight=.5*(.9 if f==1 else .1)
                for j,c in enumerate((1,1 if x*pol==g else -1)):
                    win[j]+=weight*(pol*f*(x if c==1 else y)==g)
            np.testing.assert_allclose(win,[.5,.5 if same else .9])
    print('Verified goal reversal identity and informative cue-control comparison')
if __name__=='__main__':verify()
