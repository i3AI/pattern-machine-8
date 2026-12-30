from run import *
import json
PHASES=dict(Before=np.arange(G-512,G),All=np.arange(G,D),Changed=np.arange(CHANGES[-1],D),
            Late=np.arange(D-640,D),Early=np.concatenate([np.arange(t,t+128) for t in CHANGES]))
wt=np.eye(16)[np.random.default_rng(862).integers(16,size=(20000,16))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(wt@x,[2.5,97.5]),int((x>0).sum()),np.median(x),x.min(),SEEDS[x.argmin()]]
def score(N,c):
    rows=[load(seed,N,c) for seed in SEEDS]
    ans={}
    for m in METRICS:
        a=np.stack([r[m] for r in rows])
        tab=ans[m]=dict(curve=a.mean(0).reshape(32,128,K).mean(1).T.tolist())
        for p,j in PHASES.items():
            y=a[:,j].mean(1)
            diff={n+'-'+NAMES[k]:stat(y[:,l]-y[:,k]) for k in [0,2] for l,n in enumerate(NAMES) if l!=k}
            tab[p]=dict(mean=dict(zip(NAMES,y.mean(0))),diff=diff,raw=y.tolist())
    a=np.stack([r['sourceCost'].mean(0) for r in rows])
    ans['source']={p:stat(a[:,j].mean(1)) for p,j in PHASES.items()}
    return ans

def decide_tests(z):
    for p in ('All','Changed'):
        for m in ['cost','effect']:
            for model in ['Align','Free']:
                alts=['Fixed','Plain','Late','Off']+(['Idle'] if m=='cost' else [])+(['Free'] if model=='Align' else [])
                print(p,m,model,'failed',[k for k in alts if z[m][p]['diff'][k+'-'+model][1]<=0])
if __name__=='__main__':
    data={c+str(N):score(N,c) for N in WIDTHS for c in CASES}
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False))
    for key,z in data.items():
        print(key,*NAMES)
        for m in METRICS:
            for p in ['Before','All','Changed']:
                print(m,p,*[round(x,6) for x in z[m][p]['mean'].values()])
        decide_tests(z)
