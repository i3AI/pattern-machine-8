from run import *
import json
PHASES={'Before':(1536,G),'Early':(G,G+256),'Hidden':(G,D),'Late':(3584,D)}
METRICS=['forecast','cost']
draws=np.random.default_rng(857).integers(len(SEEDS),size=(20000,len(SEEDS)))
weights=np.array([np.bincount(a,minlength=len(SEEDS)) for a in draws])/len(SEEDS)


def stat(a):
    return [a.mean(),*np.percentile(weights@a,[2.5,97.5]),int((a>0).sum()),np.median(a),a.min(),SEEDS[a.argmin()]]


def scores(c,n):
    output={}
    paired={}
    for r in REGIMES:
        collected=[load(s,c,n,r) for s in SEEDS]
        for group in ([r,'Twin'] if r=='Swap' else [r]):
            res=output[group]={}
            paired[group]={}
            for met in METRICS:
                k='twin'+met.title() if group=='Twin' else met
                vals=np.array([a[k] for a in collected])
                # Clean receives privileged information. No oracle comparison in the twin.
                ids=[i for i in range(K) if (i!=6 or group!='Twin') and (i<8 or met=='cost')]
                y=vals[:,:,ids]
                item=res[met]={}
                if group!='Twin':
                    item['curve']=y.mean(0).reshape(32,128,-1).mean(1).T.tolist()
                for p,(lo,hi) in PHASES.items():
                    if p=='Before' and group=='Twin':continue
                    v=y[:,lo:hi].mean(1)
                    paired[group][met+p]=v
                    item[p]=dict(raw=v.tolist(),mean={NAMES[i]:v[:,j].mean() for j,i in enumerate(ids)},
                                 diff={NAMES[i]:stat(v[:,j]-v[:,0]) for j,i in enumerate(ids) if i})
    for key,a in paired['Swap'].items():
        b=paired['Stable'][key]
        output.setdefault('penalty',{})[key]={NAMES[i]:stat(a[:,i]-b[:,i]) for i in [0,4,5]}
    return output


if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==160
    data={}
    for c in CASES:
        for n in WIDTHS:
            data[c+str(n)]=row=scores(c,n)
            for m in METRICS:
                print(c,n,m)
                for r in ['Stable','Swap','Twin']:
                    print(r,' '.join(f'{k} {v:.5f}' for k,v in row[r][m]['Late']['mean'].items()))
                print('Swap',[(k,*np.round(v[:3],6)) for k,v in row['Swap'][m]['Late']['diff'].items() if v[1]<=0])
    (BASE/'summary.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
