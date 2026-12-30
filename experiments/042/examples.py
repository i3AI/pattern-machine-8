import json
from run import *


def extract(a,raw,extra):
    def block(age,kind,u,t):
        key=f'{age}_{kind}_'
        b=t+age
        site=a['focal'][u]
        contacts=a[key+'links'][u,b].astype(int)
        x=raw[t+E,:,0,site].astype(float)
        z=a['sites'][u,contacts%11]
        ring=contacts//11
        views=kind in (3,4)
        peers=np.stack([extra[t+E,:,h-1,j] if h and views else raw[t+E,:,h,j] for h,j in zip(ring,z)]).astype(float)
        coeff=a[key+'lower'][u,b]
        private=np.column_stack([np.ones(H),np.lib.stride_tricks.sliding_window_view(x,4)[:H]])
        local=private@coeff[:5]
        signals=np.stack([np.column_stack([private,np.lib.stride_tricks.sliding_window_view(p,4)[:H]])@v for p,v in zip(peers,coeff[5:].reshape(3,9))],1)
        w=a[key+'upper'][u,b]
        old=a[key+'upper'][u,age]
        forecasts=np.stack([local+signals@w,local+signals[:,0],local+signals.sum(1),local+signals@old,local],1)
        np.testing.assert_allclose(((forecasts-x[7:,None])**2).sum(0),a[key+'loss'][u,b],atol=1e-8)
        pos,loc=geometry(site,z,E+t)
        return forecasts,x,dict(links=contacts.tolist(),site=loc.tolist(),pos=int(pos),ring=ring.tolist(),
            visits=a[key+'visits'][u,b].tolist(),weights=w.tolist()),peers,signals
    # Common extremes over all queried times in Long, Independent 132.
    best=(float('inf'),)
    worst=(-float('inf'),)
    for u in range(4):
        for t in range(64):
            y,x,*_=block(384,2,u,t)
            harm=(y[:,0]-x[7:])**2-(y[:,4]-x[7:])**2
            best=min(best,(float(harm.min()),u,t,int(harm.argmin())))
            worst=max(worst,(float(harm.max()),u,t,int(harm.argmax())))
    samples=[]
    for u,t,q in [(0,0,0),(0,16,0),(2,16,0),(0,47,0),(0,48,0),(0,63,0),worst[1:],best[1:]]:
        results=[]
        for age in AGES:
            variants=[]
            for j in range(len(KINDS)):
                pred,x,info,peers,delta=block(age,j,u,t)
                variants.append(dict(info,pred=pred[q].tolist(),peers=peers[:,q:q+4].tolist(),delta=delta[q].tolist()))
            results.append(variants)
        samples.append(dict(u=u,t=t,q=q,addr=int(a['focal'][u]),x=x[q:q+4].tolist(),y=float(x[q+7]),variants=results))
    return samples


if __name__=='__main__':
    records={}
    for c in CASES:
        records[c]={}
        for j in range(0,20,5):
            seeds=SEEDS[j:j+5]
            raw,extra=generate(seeds,c)
            for i,s in enumerate(seeds):
                a=load(s,c)
                assert digest(raw[i])==a['rawHash'] and digest(extra[i])==a['extraHash']
                records[c][s]=extract(a,raw[i],extra[i])
            print(c,j,flush=True)
    (BASE/'examples.json').write_text(json.dumps(records,allow_nan=False,separators=(',',':'))+'\n')
