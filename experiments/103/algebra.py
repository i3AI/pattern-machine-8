"""Check the path counting argument on finite schedules, no trained network."""
from itertools import product
from math import comb

def feasible(wait):
    return all(x >= y + 2 for x,y in zip(wait,wait[1:]))

def check():
    for length in range(2,10):
        for d in range(1,min(length,5)):
            n=sum(feasible(w) for w in product(range(length),repeat=d+1))
            assert n==comb(length-d,d+1)
            def wave(direction):
                # site 0 closes at 0, site j at -direction*j modulo length
                return sum(feasible([(-direction*j-t-j)%length for j in range(d+1)])
                           for t in range(length))
            assert wave(1)==max(0,length-2*d)
            assert wave(-1)==0
    print('Checked independent phases, upstream and downstream waves')
if __name__=='__main__':check()
