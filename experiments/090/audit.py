"""Rebuild private sufficient statistics and slow regressions from the streamed evidence."""
from score import *
def near(a,b):
    np.testing.assert_allclose(a,b,atol=2e-6,rtol=2e-6)
def verify(i):
    r=world(i);z=read(i);n=job(i)[0]
    ns=len(SEEDS)
    shape=(M,ns,n)
    A=np.zeros((*shape,2,6,2));C=A.copy()
    cov=np.zeros((*shape,n,n));xy=np.zeros((*shape,n,1))
    selfA=np.zeros((ns,n));selfC=selfA.copy()
    prev=np.zeros(shape);records=[]
    # Independent parallel record of one alternative update to the deployed maps.
    altC=C[0].copy();altA=A[0].copy()
    examples=[];tests=masks(r)
    requests={}
    for seed in range(ns):
        for src in range(2):
            for w in ['Lag','Private','Stable','Novel']:
                hits=np.argwhere(tests[w][seed]&(np.arange(n)%2==src))
                assert len(hits)>0
                b,j=hits[len(hits)//2]
                requests.setdefault(int(b),[]).append((seed,int(j),w))
    for b in range(B):
        def saved(name):
            a=z[name][b]
            return a.swapaxes(0,1)
        fc=saved('prediction')
        choice=saved('choice')
        rd=saved('read')
        wr=saved('write')
        assert ((rd==0)|(rd==1)).all() and ((wr==0)|(wr==1)).all()
        assert np.all(choice[9:]==choice[0])
        x=np.broadcast_to(prev[:,:,None,:],cov.shape[:-1]).copy()
        for k in [2,3,10]:x[k]*=np.eye(n)
        x[4]=0 if b==0 else z['raw'][b-1,:,4,None,:]
        x[5]=0 if b<33 else z['d'][b-33,:,5,None,:]
        x[5,:,np.arange(n),np.arange(n)]=prev[5].T
        chol=np.linalg.cholesky(cov+np.eye(n))
        weights=np.linalg.solve(chol.swapaxes(-1,-2),np.linalg.solve(chol,xy))[...,0]
        parts=weights*x
        p=parts.sum(-1)
        p[6]=prev[6].mean(1)[:,None];p[7:9]=0
        near(p,saved('p'))
        expect=(p>0);expect[8]=r['mode'][:,b]
        assert np.all((expect==rd)|(abs(p)<2.e-6))
        assert np.array_equal(rd[8],r['mode'][:,b]) and not rd[7].any()
        slopes=C/(A+1)
        take=np.indices(shape,sparse=True)
        chosen=slopes[(*take,rd)]
        value=(chosen**2).sum(-1)
        normal=np.where(r['explore'][:,b],r['draw'][:,b],value.argmax(3)[...,None])
        near(choice[:9],normal[:9])
        v=r['y'][:,b]
        h=r['label'][:,b]
        sensors=np.take_along_axis(v[None,:,:,:,:6],choice[...,None],-1)[...,0]
        mm,ss,jj,tt=np.indices(choice.shape,sparse=True)
        both=np.stack([slopes[mm,ss,jj,k,choice] for k in (0,1)],axis=3)
        allpred=np.clip(both*sensors[:,:,:,None,:,None],-1,1)
        pred=allpred[(*take,rd)]
        near(pred,fc)
        teach=r['teach'][:,b]
        obs=np.eye(T,dtype=bool)[teach].any(2)
        assert np.all(obs.sum(-1)==4)
        taught=np.eye(2)[h]*obs[...,None]
        truth=v[...,6:]
        err=(((allpred-truth[None,:,:,None])**2)*taught[None,:,:,None]).sum((-2,-1))/4
        # The sign of a near-tie depends on reduction order. Preserve issue
        # arithmetic for the fork and check it against the masked sum above.
        ordered=[]
        for u in range(4):
            tm=teach[:,:,u]
            ss0,j0=np.indices((ns,n),sparse=True)
            ch=h[ss0,j0,tm]
            ordered.append((allpred[mm,ss,jj,np.arange(2),tm[...,None],ch[...,None]]-truth[ss0,j0,tm,ch][...,None])**2)
        ordered=np.stack(ordered,-1).mean(-1)
        near(ordered,err)
        d=ordered[:,:,:,0]-ordered[:,:,:,1]
        np.testing.assert_equal(d.astype('f'),saved('d'))
        raw=(sensors*(truth*taught).sum(-1)).sum(-1)/4
        near(d,saved('d'));near(raw,saved('raw'))
        total=d+p;total[[1,3,9]]=d[[1,3,9]]
        total[6]=d[6].mean(1)[:,None]+p[6]
        total[7]=-1;total[8]=2.*r['mode'][:,b]-1
        assert np.all(((total>0)==wr)|(abs(total)<2.e-6))
        assert not wr[7].any() and np.array_equal(wr[8],r['mode'][:,b])
        # Hold all future decisions and evidence identical.
        other=(selfC/(selfA+1)*prev[0]>0).astype(int)
        alt=altC/(altA+1)
        aa=np.indices((ns,n),sparse=True)
        forecast=alt[(*aa,rd[0])]
        fork=(np.take_along_axis(forecast,choice[0,...,None],axis=2)*sensors[0,...,None]).clip(-1,1)
        def hidden(a):
            return (((a-truth)**2)*np.eye(2)[1-h]).sum(-1).mean(-1)
        loss=hidden(pred[0])
        adv=hidden(allpred[0][(*aa,other)])-loss
        write=hidden(fork)-loss
        best=np.minimum(*[hidden(allpred[0,:,:,k]) for k in (0,1)])-loss
        records.append(np.stack([adv,write,best,other!=rd[0],(d[0]>0)!=wr[0]],-1))
        for seed,j,w in requests.get(b,[]):
            out=dict(job=i,b=b,seed=seed,site=j,event=w,mode=r['mode'][seed,b,j],teach=teach[seed,j],
                     choice=choice[:,seed,j],input=v[seed,j,: ,:6],target=truth[seed,j],h=h[seed,j],
                     forecast=fc[:,seed,j],p=p[:,seed,j],d=d[:,seed,j],rd=rd[:,seed,j],wr=wr[:,seed,j],
                     prev=prev[0,seed],parts=parts[0,seed,j],selfRead=other[seed,j],fork=fork[seed,j],
                     errors=err[:,seed,j],adv=adv[seed,j],effect=write[seed,j])
            examples.append({k:a.tolist() if hasattr(a,'tolist') else a for k,a in out.items()})
        selfA=.995*selfA+prev[0]**2;selfC=.995*selfC+prev[0]*d[0]
        cov=.995*cov+x[...,None]*x[...,None,:]
        xy=.995*xy+(x*d[...,None])[...,None]
        prev=d
        altC=C[0].copy();altA=A[0].copy()
        for t in range(4):
            time=teach[:,:,t]
            port=choice[(*take,time)]
            ch=h[(*aa,time)]
            val=sensors[(*take,time)]
            y=truth[(*aa,time,ch)]
            a=(*take,wr,port,ch)
            A[a]+=val**2;C[a]+=val*y
            q=(*aa,(d[0]>0).astype(int),port[0],ch)
            altA[q]+=val[0]**2;altC[q]+=val[0]*y
    assert len(examples)==96
    (BASE/f'examples{i}.json').write_text(json.dumps(examples,separators=(',',':'),allow_nan=False))
    np.save(BASE/f'effects{i}.npy',np.stack(records,1))
    print('verified',i,flush=True)
if __name__=='__main__':verify(int(sys.argv[1]))
