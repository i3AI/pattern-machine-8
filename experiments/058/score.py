from run import *
import json

PHASES={'Early':(0,512),'Life':(0,D),'Late':(3072,D)}
METRICS=['forecast','cost']
indices=np.random.default_rng(858).integers(len(SEEDS),size=(20000,len(SEEDS)))
weights=np.array([np.bincount(a,minlength=len(SEEDS)) for a in indices])/len(SEEDS)


def stat(x):
    return [x.mean(),*np.percentile(weights@x,[2.5,97.5]),int((x>0).sum()),np.median(x),x.min(),SEEDS[x.argmin()]]


def collect(n):
    # Collapse only within seed and process. Never pool directions.
    values={}
    for r in REGIMES:
        rows=[load(s,n,r) for s in SEEDS]
        for m in METRICS:
            values[r,m]=np.stack([a[m] for a in rows])
        del rows
    result={}
    for w,c in enumerate(CASES):
        for t,test in enumerate(TESTS):
            for m in METRICS:
                item=result[c+test+m]={}
                means={}
                for r in REGIMES:
                    vals=values[r,m][:,w,t,:,:8 if m=='forecast' else K]
                    kinds=NAMES[:vals.shape[-1]]
                    curr=item[r]={'curve':vals.mean(0).reshape(32,128,-1).mean(1).T.tolist()}
                    for p,(start,end) in PHASES.items():
                        a=means[r,p]=vals[:,start:end].mean(1)
                        curr[p]=dict(raw=a.tolist(),mean=dict(zip(kinds,a.mean(0))),diff={
                          kinds[i]+'-'+kinds[j]:stat(a[:,i]-a[:,j]) for j in [0,1]
                          for i in range(j+1,len(kinds))})
                for p in PHASES:
                    delta=means['Related',p]-means['Independent',p]
                    item[p]={k:stat(delta[:,2]-delta[:,j]) for j,k in enumerate(kinds[:2])}
    return result


def test(row,m,model):
    u=row['Unfamiliar'+m]
    controls=['Local','Passive','Blind','Wrong']+(['Idle','Random'] if m=='cost' else [])
    late=u['Related']['Late']['diff']
    return all(late[k+'-'+model][1]>0 for k in controls) and u['Late'][model][1]>0


def select(data,n,c):
    return {k[len(c):]:v for k,v in data[str(n)].items() if k.startswith(c)}


if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==80
    data={str(n):collect(n) for n in WIDTHS}
    (BASE/'summary.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    for n in WIDTHS:
        for c in CASES:
            row=select(data,n,c)
            for m in METRICS:
                print(c,n,m,[test(row,m,x) for x in NAMES[:2]])
                for t,r in [('Unfamiliar','Related'),('Familiar','Related'),('Unfamiliar','Independent')]:
                    a=row[t+m][r]['Late']
                    print(t[0],r[0],' '.join(f'{i} {v:.5f}' for i,v in a['mean'].items()))
