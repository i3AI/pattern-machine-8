from run import *
import json
W=np.eye(12)[np.random.default_rng(877).integers(12,size=(20000,12))].mean(1)
def stat(x):
    return [x.mean(),*np.percentile(W@x,[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),SEEDS[x.argmin()]]
def windows(r,k):
    t=np.arange(N);mid=(t>=2048)&(t<4096);rep=r['prev']>=0
    return dict(Life=t>=0,Start=t<2048,Change=mid,Return=t>=4096,EarlyChange=mid&(t<2176),
                EarlyReturn=(t>=4096)&(t<4224),Repeat=mid&rep,New=mid&~rep,
                Distant=mid&rep&((r['cur']-r['prev'])>k),Updated=mid&(r['visit']>=3))
def intervals(r):
    ends=[np.r_[0,e] for e in [r['cuts'],np.arange(26,T,26),r['ends']]]
    hit=r['win']>=0
    z=np.take_along_axis(r['slots'][:,[0,1,2,3,0,0,0,0]],r['win'][...,None],axis=2)[...,0]*hit
    limits=[]
    for i,j in enumerate([0,0,1,2,0,0,0,0]):
        limits.append(np.stack([ends[j][np.maximum(z[:,i]-1,0)],ends[j][z[:,i]]],-1))
    h=r['prev']+1
    return np.stack(limits,1),np.stack([ends[2][np.maximum(h-1,0)],ends[2][h]],-1)
def row(s,k,d):
    r=read(s,k,d);ends,truth=intervals(r)
    lo,hi=ends.transpose(2,0,1);a,b=truth.T[:,:,None]
    iou=np.maximum(0,np.minimum(b,hi)-np.maximum(a,lo))/np.maximum(1,np.maximum(b,hi)-np.minimum(a,lo))
    regret=r['pay'].max(1)[:,None]-r['reward']
    out={}
    for name,q in windows(r,k).items():
        assert q.any()
        out[name]=dict(count=int(q.sum()),regret=regret[q].mean(0),reward=r['reward'][q].mean(0),
            mse=((r['pred'][q]-r['reward'][q])**2).mean(0),read=(r['win'][q]>=0).mean(0),
            overlap=iou[q].mean(0),work=r['work'][q].mean(),energy=r['energy'][q].mean())
    return out
def summarize(k,d):
    rows=[row(s,k,d) for s in SEEDS]
    out={}
    for name in rows[0]:
        raw={key:np.asarray([z[name][key] for z in rows]) for key in rows[0][name]}
        v=raw['regret'];size=9 if name in ('Life','Start') else 10
        pairs=[(0,i) for i in range(1,size)]+[(i,7) for i in range(1,size) if i!=7]
        out[name]=dict(raw={key:x.tolist() for key,x in raw.items()},means={key:x.mean(0).tolist() for key,x in raw.items()},
                       pairs={NAMES[i]+NAMES[j]:stat(v[:,j]-v[:,i]) for i,j in pairs},
                       stats={NAMES[i]:stat(v[:,i]) for i in range(size)})
    return out
if __name__=='__main__':
    assert len(list((BASE/'runs').glob('*.npz')))==48
    z={name+str(k):summarize(k,d) for k in SIZES for d,name in enumerate(DOM)}
    (BASE/'summary.json').write_text(json.dumps(z,allow_nan=False))
    for key,c in z.items():
        print(key)
        for name in ['Life','Repeat','New','Distant','Updated','EarlyChange','EarlyReturn','Change','Return']:
            p=c[name]['pairs'];m=c[name]['means']
            print(name,np.round(m['regret'],3),np.round(p['LiveLocal'][:3],4))
