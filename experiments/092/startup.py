"""Paired startup and control checks for registered and diagnostic paths."""
from score import *
def extract():
    out={}
    def records(root,i):
        with np.load(root/'runs'/f'{i:02d}.npz') as z:
            return z['helper'],z['total'],z['action']
    for k in range(12):
        both=[]
        for i in range(4*k,4*k+4):
            a,w,x=records(HERE,i)
            b,v,y=records(HERE/'repeat',i)
            assert not a[:,32:,0].any() and not w[:,::2,1:].any()
            assert not w[:2,:,1:].any() and not v[:2,:,1:].any()
            assert not v[2,::2,1:].any() and np.all(np.linalg.norm(v[3,::2,1:,0],axis=1)>0)
            np.testing.assert_array_equal(x[:,:,[1,5]],y[:,:,[1,5]])
            np.testing.assert_array_equal(x[:,:,0],x[:,:,2]);np.testing.assert_array_equal(x[:,:,0],x[:,:,3])
            np.testing.assert_array_equal(a[:,:32],b[:,32:64])
            def frac(t):
                return (t!=0).mean((1,3))
            both.append(np.stack([[frac(h[:,u:v0,:2]) for u,v0 in [(0,32),(32,64),(64,96),(96,D),(3456,D)]] for h in [a,b]]))
        rate=np.concatenate(both,axis=2)
        costs=[]
        for root in (HERE,HERE/'repeat'):
            parts=[]
            for i in range(4*k,4*k+4):
                with np.load(root/'evidence'/f'{i:02d}.npz') as z:parts.append(z['helperCost'][:,0])
            costs.append(np.concatenate(parts))
        costs=np.array(costs)
        out[str(k)]=dict(raw=rate.tolist(),rate=rate.mean(2).tolist(),cost=costs.mean(1).tolist(),
               extra=[interval(v) for v in (costs[1]-costs[0]).T[:2]])
    return out
if __name__=='__main__':
    r=extract()
    (HERE/'startup.json').write_text(json.dumps(r,allow_nan=False))
    for k in range(0,12,3):print(k,np.round(r[str(k)]['rate'],4),np.round(np.array(r[str(k)]['extra'])[:,:3],4))
