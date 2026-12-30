from run import *
import json
lib=ct.CDLL(str(BASE/'omit.so'))
probe=lib.omit130;probe.argtypes=[ct.c_int]+[ct.c_void_p]*12;probe.restype=ct.c_double
evaluate=lib.evaluate130;evaluate.argtypes=[ct.c_int]+[ct.c_void_p]*5;evaluate.restype=None
def one(i):
    n=cfg(i)[1];d=4*n;r=d//2-2
    a=prev.Agent(i,0);u=Upper(i);cached=np.zeros((3,2*d-4))
    obs=np.empty((16384,4,n));reg=np.empty((32,n),np.int32)
    score=[];l=0;S=np.zeros(n//2)
    for j,(x,coin,g) in enumerate(experience(i)):
        if len(score)*512>=cut(i)[6]:break
        for h in range(0,len(x),512):
            k=l%16384;data=x[h:h+512]
            v=a.step(data,coin[h:h+512],np.zeros(n))
            obs[k:k+512]=np.stack([v[:,0],v[:,1],data,v[:,3]],1);reg[k//512]=g
            l+=512
            if k+512==16384:
                z=np.zeros((512,d));raw=np.zeros_like(z);M=np.zeros((2,r,2,4,8))
                encode(n,512,*ptr(obs,z,raw))
                data=np.vstack((u.last,z[:-1]));u.last=z[-1]
                out=np.empty((512,4,d))
                err=probe(d,*ptr(data,z,u.T,u.W,u.e,u.h,u.v,M,u.R,out,reg,cached))
                assert err<1e-8
                u.T=align.update(u.T,u.cov,M/256,0,None)
                u.R=prev.down(u.R,u.C,M/256)
                sc=np.zeros((32,5))
                evaluate(n,*ptr(obs,out,reg,S,sc))
                score.extend(sc)
                if l>=cut(i)[6]:break
    t=cut(i)//512
    # Turn need not end at a 512-block release. Finish using the next actual visits.
    ref=load(i)['score']
    p=np.array(score);result=[]
    for end in (t[3],t[6]):
        idx=np.arange(end-128,end)
        np.testing.assert_allclose(p[idx][:,[0,4]],ref[idx,:2,3,0],atol=1e-8,rtol=1e-11)
        result.append(p[idx]/(n*128))
    np.save(BASE/'omit'/f'{i:02d}.npy',np.array(result));print(i,'ok',flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:
        for x in sys.argv[1:]:one(int(x))
    else:
        ids=np.random.default_rng(933).integers(12,size=(20000,12));z={}
        for j,n in enumerate(WIDTHS):
            x=np.array([np.load(BASE/'omit'/f'{i:02d}.npy').mean((0,1)) for i in range(j,36,3)])
            diff=x-x[:,:1]
            z[n]=dict(values=x.tolist(),mean=x.mean(0).tolist(),cost=diff.mean(0).tolist(),bounds=np.percentile(diff[ids].mean(1),[2.5,97.5],axis=0).T.tolist())
            print(n,z[n]['mean'],z[n]['bounds'])
        (BASE/'omission.json').write_text(json.dumps(z)+'\n')
