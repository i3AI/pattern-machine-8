from run import *
import json
W=np.eye(16)[np.random.default_rng(873).integers(16,size=(20000,16))].mean(1)
def stats(x):
    return [float(x.mean()),*np.percentile(W@x,[2.5,97.5]),int(sum(x>0)),float(np.median(x)),float(x.min()),SEEDS[int(x.argmin())]]
def windows(signal):
    t=np.arange(N)
    masks={'Life':t>=0,'Useful':signal,'Independent':~signal}
    for i,name in enumerate(('Start','Swap','Return')):
        k=t-i*2048
        masks[name]=(k>=0)&(k<2048)
        masks[name+'Early']=(k>=0)&(k<256)
        masks[name+'Late']=(k>=1024)&(k<2048)
    return masks
def read(s,n,d,b):
    with np.load(path(s,n,d,b)) as z:r=dict(z)
    r['keep']=np.unpackbits(r['keep'],axis=-1).astype(bool)
    return r
def predictions(a,r):
    t=np.arange(N)
    win=r['win']
    values=a['content'][t[:,None],win]*(win>=0)[...,None]
    pred=np.zeros((N,len(NAMES),8))
    pred[:,[0,1,2,3,4,5,6,7,11]]=values*r['gain'][...,None]
    pred[:,10]=values[:,0]*r['old'][:,None]
    dense=np.einsum('bi,bni,bnj->bj',a['request'],a['key'],a['content'])
    pred[:,8]=dense*np.repeat(r['dw'],B)[:,None]
    return pred
def row(a,r):
    t=np.arange(N);u=a['requested']
    loss=((predictions(a,r)-a['target'][:,None])**2).mean(-1)
    hit=r['win']==u[:,None]
    false=(r['win']>=0)&~hit
    kept=r['keep'][t,:,u]
    keys=windows(a['signal'])
    def subset(mask):
        z=loss[mask].mean(0)
        return {'mse':z,'saving':100*(1-z/z[9]),'kept':100*kept[mask].mean(0),'hit':100*hit[mask].mean(0),'false':100*false[mask].mean(0),'count':int(sum(mask))}
    return {k:subset(m) for k,m in keys.items()},loss.reshape(-1,256,12).mean(1)
def summarize(items):
    out={}
    for key in items[0]:
        data={k:np.array([a[key][k] for a in items]) for k in items[0][key]}
        y=data['saving']; valid=[i for i in range(12) if i!=10 or key.startswith(('Swap','Return'))]
        out[key]={'raw':{k:a.tolist() for k,a in data.items()},'means':{k:a.mean(0).tolist() for k,a in data.items()},
                  'stats':{NAMES[i]:stats(y[:,i]) for i in valid},
                  'vs':{NAMES[i]:stats(y[:,0]-y[:,i]) for i in valid if i},
                  'transfer':stats(y[:,11]-y[:,5])}
    return out
def case(s,n,d):
    base=draw(s,n,d)
    return [row(reorder(base,b),read(s,n,d,b)) for b in range(2)]
def result(n,d):
    values=[case(s,n,d) for s in SEEDS]
    out={}
    for b,key in enumerate(['Ordered','Shuffled']):
        q=out[key]=summarize([v[b][0] for v in values])
        q['curve']=np.mean([v[b][1] for v in values],axis=0).tolist()
    def gap(key):
        y=np.array(out[key]['Life']['raw']['saving'])
        return y[:,0]-y[:,5]
    out['continuity']=stats(gap('Ordered')-gap('Shuffled'))
    return out
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==128
    print(NAMES)
    z={}
    for n in SIZES:
        for d in range(2):
            k=DOM[d]+str(n)
            r=z[k]=result(n,d)
            print(k,flush=True)
            for key in ['Life','StartLate','SwapEarly','SwapLate','ReturnLate']:
                t=r['Ordered'][key]
                print(key,np.round(t['means']['saving'],2),'Across−Random',round(t['transfer'][1],3))
            print('bounds',{k:round(w[1],2) for k,w in r['Ordered']['Life']['vs'].items()})
            print('shuffled',np.round(r['Shuffled']['Life']['means']['saving'],2),'interaction',np.round(r['continuity'][:3],3))
    (BASE/'summary.json').write_text(json.dumps(z,allow_nan=False))
