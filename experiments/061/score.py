from run import *
import json
PHASES=dict(Before=(0,H),All=(H,D),First=(H,J),Second=(J,D),Early=(J,J+128),Late=(D-256,D))
wt=np.eye(16)[np.random.default_rng(861).integers(16,size=(20000,16))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(wt@x,[2.5,97.5]),int((x>0).sum()),np.median(x),x.min(),SEEDS[x.argmin()]]
def score(N,c):
    rows=[load(seed,N,c) for seed in SEEDS]
    ans={}
    for m in METRICS:
        a=np.stack([r[m] for r in rows])
        tab=ans[m]=dict(curve=a[:,H:].mean(0).reshape(16,64,K).mean(1).T.tolist())
        for p,(l,h) in PHASES.items():
            y=a[:,l:h].mean(1)
            diff={n+'-Find':stat(y[:,j]-y[:,0]) for j,n in enumerate(NAMES) if j}
            for j in [5,6]:diff[NAMES[j]+'-Given']=stat(y[:,j]-y[:,1])
            tab[p]=dict(mean=dict(zip(NAMES,y.mean(0))),diff=diff,raw=y.tolist())
    for i,name in enumerate(['Find','Raw','Project']):
        wins=np.array([r['pick'][i]==r['true'] for r in rows])
        ans[name]=dict(related=int(wins.sum()),foil=int(sum(r['pick'][i]==r['foil'] for r in rows)),excess=stat(wins-1/N))
    return ans
def decide_tests(z):
    for p in ('All','First','Second'):
        for m in ['cost','effect']:
            alts=(['Off','Idle','Draw','Shift','Direct'] if m=='cost' else ['Off','Draw'])+(['Raw','Project'] if p=='All' else [])
            print(p,m,'failed',[k for k in alts if z[m][p]['diff'][k+'-Find'][1]<=0],
                'Given failed',[k for k in (['Off','Idle'] if m=='cost' else ['Off']) if z[m][p]['diff'][k+'-Given'][1]<=0])
    print('selection passes',z['Find']['excess'][1]>0)
if __name__=='__main__':
    data={c+str(N):score(N,c) for N in WIDTHS for c in CASES}
    (BASE/'summary.json').write_text(json.dumps(data,allow_nan=False))
    for key,z in data.items():
        print(key,*NAMES)
        for n in ['Find','Raw','Project']:print(n,z[n])
        for m in METRICS:
            print(m,*[round(x,5) for x in z[m]['All']['mean'].values()])
        decide_tests(z)
