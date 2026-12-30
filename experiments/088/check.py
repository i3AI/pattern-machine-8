"""Cross-check independent window calculations and all bootstrap contrasts."""
from score import *
def check():
    Z=json.loads((BASE/'summary.json').read_text());D={}
    eq=lambda x,y:np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-9)
    draws=np.random.default_rng(888).choice(12,(20000,12))
    def interval(v):
        return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int(sum(v>0)),np.median(v),v.min(),int(88800+v.argmin())]
    assert all(len(list((BASE/f).glob('*.json')))==48 for f in ['examples','scores'])
    for name,(k,d) in cases.items():
        records=[json.loads((BASE/'scores'/path(s,k,d).with_suffix('.json').name).read_text()) for s in SEEDS]
        for w,z in Z[name].items():
            for key,v in z['raw'].items():
                a=np.stack([r[0][w][key] for r in records])
                eq(a,v);eq(a.mean(0),z['means'][key])
            for field,contrasts in z.items():
                if field in ('raw','means'):continue
                v=np.array(z['raw'][field])
                if field in ['mute','uniform']:
                    for b in range(2):eq(interval(v[:,b]),contrasts[b])
                else:
                    for i,j in pairs:
                        if max(i,j)>=v.shape[-1]:continue
                        u=(v[:,:,i]-v[:,:,j])*(-1 if field in ('rest','level','motorError') else 1)
                        for b,y in enumerate([u[:,0],u[:,1],u[:,0]-u[:,1]]):
                            eq(interval(y),contrasts[NAMES[i]+NAMES[j]][b])
        raw={f:np.stack([r[1][f] for r in records]) for f in records[0][1]}
        active=Z[name]['Active']['raw']
        eq(raw['free'],np.array(active['payoff'])-2*np.array(active['rest']))
        eq(raw['free']-raw['price'],active['utility'])
        diag={}
        for b,condition in enumerate(conditions):
            v={key:x[:,b] for key,x in raw.items()}
            terms=dict(freeRest=v['free'][:,0]-v['free'][:,5],freeRandom=v['free'][:,0]-v['free'][:,1],
                price=v['price'][:,0],priceRandom=v['price'][:,1],difference=v['difference'][:,0]-v['difference'][:,1],
                advantage=v['alternative'][:,0]-v['incumbent'][:,0],ordinary=v['ordinary'][:,1]-v['ordinary'][:,0])
            diag[condition]={key:interval(val) for key,val in terms.items()}
        D[name]=dict(means={k:v.mean(0).tolist() for k,v in raw.items()},**diag)
        print('verified',name)
        for key,v in diag['Coupled'].items():print(key,np.round(v[:3],4))
    (BASE/'diagnosis.json').write_text(json.dumps(D,allow_nan=False))
if __name__=='__main__':check()
