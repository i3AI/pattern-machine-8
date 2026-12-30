"""Exploratory matched start. Same live Align reader, now lift the constraint."""
import sys
from pathlib import Path
import numpy as np
from run import BASE,B,G,D,K,TIMES,WIDTHS,CASES,SEEDS,inputs,run,name,load
from pm8.convention import Agreement,Unconstrained,others
from pm8.substitute import Bank
import run as experiment
from score import PHASES,stat
import json

class Release:
    def __init__(self,count,width):
        self.fit=Bank(count,width,width)
        self.fit.w[:,1:]=np.eye(width)
        self.align=Agreement(count,width)
        self.t=0

    def send(self,x):
        return self.fit(x)

    def learn(self,own,spoken):
        self.fit.observe(own,others(spoken))
        if self.t<G:
            self.align.learn(own,spoken)
            self.fit.w[:,0]=0
            self.fit.w[:,1:]=self.align.q
        self.t+=B

def replay(seed,N,c):
    experiment.Unconstrained=Release
    try:res=run(seed,N,c)
    finally:experiment.Unconstrained=Unconstrained
    anchor=load(seed,N,c)
    for k in ('action','y','effect','cost','power','both'):
        np.testing.assert_array_equal(res[k][:G+B,2],anchor[k][:G+B,0])
        np.testing.assert_array_equal(res[k][:,0],anchor[k][:,0])
    np.testing.assert_array_equal(res['teachers'],anchor['teachers'])
    return {k:v[:,2] for k,v in res.items() if k in ['cost','effect','both','power','y','msg','action','base','slope','plus','minus','state','coeff','full']}

def dest(seed,N,c):return BASE/'extra'/name(seed,N,c).name

def summary():
    out={}
    for N in WIDTHS:
        for c in CASES:
            ref=[load(s,N,c) for s in SEEDS]
            rows=[]
            for s in SEEDS:
                with np.load(dest(s,N,c)) as z:rows.append(dict(z))
            tab=out[c+str(N)]={}
            for m in ['cost','effect','power','both']:
                x=np.stack([r[m] for r in rows])
                y=np.stack([r[m][:,0] for r in ref])
                tab[m]={}
                for p,j in PHASES.items():
                    vals=x[:,j].mean(1)
                    tab[m][p]=dict(raw=vals.tolist(),mean=vals.mean(),diff=stat(vals-y[:,j].mean(1)))
                tab[m]['curve']=x.mean(0).reshape(32,128).mean(1).tolist()
                if m!='both':print(N,c,m,*[np.round([tab[m][p]['mean'],tab[m][p]['diff'][1]],6) for p in ('All','Changed','Late')])
    (BASE/'release.json').write_text(json.dumps(out,allow_nan=False))

if __name__=='__main__':
    if len(sys.argv)==1:summary()
    else:
        i=int(sys.argv[1]);N,c=WIDTHS[i//2],CASES[i%2]
        for seed in SEEDS:np.savez_compressed(dest(seed,N,c),**replay(seed,N,c))
        print(N,c,'Release saved')
