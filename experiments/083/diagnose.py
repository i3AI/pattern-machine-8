from score import *
from pm8.translate import centered,learn

def trace(s,n):
    r=read(s,n);a=features(r)
    issue=np.arange(T//8)[:,None]*8+r['phase']
    peer=r['contacts'][:,0].repeat(16,0)
    j=(issue-r['phase'][peer])//8
    sender=np.maximum(j,0)
    valid=(a['ids'][sender,peer]>=0)&(j>=0)[:,:,None]
    dates=np.where(valid,a['mid'][sender,peer],40000)
    pos=np.zeros_like(a['ids'],dtype=np.int16)
    # Count intervals ending to the left of the nearest-midpoint boundaries.
    for i in range(23):
        boundary=dates[:,:,i]+dates[:,:,i+1]
        pos+=(2*a['mid']>boundary[:,:,None])&valid[:,:,i+1,None]
    raw=np.take_along_axis(a['h'][sender,peer],pos,axis=-1)*valid[:,:,:1]
    msg=centered(raw,a['ids']>=0)
    z,w=learn(a['h'],msg,a['y'])
    k=np.where(a['ids']>=0,z,-np.inf).argmax(-1)
    pick=np.take_along_axis(a['ids'],k[...,None],-1)[...,0]
    pick[a['ids'][:,:,1]<0]=-1
    r['chosen'][0]=pick
    p=play(r,a)[:,0]
    y=np.stack([r['x'][1:-1],r['x'][2:]])
    costs=((p-y)**2).mean((1,3))
    np.savez_compressed(BASE/'bridge'/path(s,n).name,chosen=pick,weights=w,loss=costs,sha=digest(p))
def merge():
    z=json.loads((BASE/'summary.json').read_text())
    out={}
    for n,d in CASES:
        k=key(n,d)
        c=np.array([np.load(BASE/'bridge'/path(s,n).name)['loss'][:,d] for s in SEEDS])
        a=np.array(z[k]['Life']['raw']['loss'])
        values={'BridgeTranslate':a[:,:,0]-c,'AgeBridge':c-a[:,:,3],'BridgeLocal':a[:,:,8]-c}
        out[k]=dict(raw=c.tolist(),**{tag:[stat(v[:,h]) for h in range(2)] for tag,v in values.items()})
        print(k,np.round(c.mean(0),5),np.round(np.array([out[k][tag][0][:3] for tag in values]),5))
    (BASE/'diagnosis.json').write_text(json.dumps(out,allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)>1:trace(*job(int(sys.argv[1])))
    else:merge()
