"""Replay estimates independently, including coordinate and observation changes."""
from score import *


def check(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-8,atol=2e-8)


def solve(g):
    return np.linalg.solve(g[...,:-1,:-1]+np.eye(g.shape[-1]-1),g[...,:-1,-1:])[...,0]


def outer(v):
    return v.swapaxes(-1,-2)@v


def replay(items):
    cfg=[config(int(a['seed'])) for a in items]
    get=lambda k:np.concatenate([a[k] for a in items],1)
    raw=get('raw').astype(float)
    alt=np.concatenate([raw[:96],get('world')])
    n=len(items)*N
    m=3*n
    ids=np.arange(m)
    j=ids[:,None]
    group=ids//3
    offset=ids//36*36+ids%3
    I=np.tile(np.eye(3),(n,1,1))
    ranks=np.concatenate([a['ranks'] for a in cfg],axis=1)
    perm=np.hstack([a['donor'] for a in cfg])+np.arange(n)//N*N
    for a,k in zip(items,cfg):
        assert np.all(np.sort(k['layout'].ravel())==np.arange(36))
        assert k['mask'].sum()==2
        check(k['mixing']@k['mixing'].swapaxes(1,2),I[:N])
    init=dict(old=I,links=np.column_stack([np.vstack([a['first'] for a in cfg]),ids%N]),
              scores=np.zeros((m,3)),private=np.zeros((m,6,6)),contacts=np.zeros((m,3,10,10)),
              top=np.zeros((m,4,4)),dense=np.zeros((m,50,50)))

    def part(state,x,truth,b,e,prefix,mode,dense=False):
        ref=lambda k:get(prefix+k)
        frozen=mode in ('Locked','Repair')
        links=ref('links').reshape(e-b,m,3).astype(int)
        savedloss,savedsample=ref('loss'),ref('sample')
        if mode in LEARN:maps,evidence=ref('matrix'),ref('evidence')
        if dense:
            vp=prefix.replace('Direct_','Vector_')
            vl,vs=get(vp+'loss'),get(vp+'sample')
        old,c,score,private,contacts,top,G=[state[k] for k in ('old','links','scores','private','contacts','top','dense')]
        for t in range(b,e):
            u=t-b
            if t%2==0 and not frozen:
                if t:
                    order=np.argsort(-score,axis=1,kind='stable')[:,:2]
                    score[:,:2]=score[j,order]
                    score[:,2]=0
                    contacts[:,:2]=contacts[j,order]
                    contacts[:,2]=0
                    c[:,:2]=c[j,order]
                    if dense:
                        # Gather by old slot, then delete the departing slot.
                        col=np.hstack([np.tile(np.arange(13),(m,1)),(13+12*order[:,:,None]+np.arange(12)).reshape(m,24),np.full((m,1),49)])
                        keep=np.r_[0:37,49]
                        kept=G[ids[:,None,None],col[:,:,None],col[:,None,:]]
                        G.fill(0)
                        G[:,keep[:,None],keep]=kept
                np.testing.assert_array_equal(c[:,:2],links[u,:,:2])
                opts=[]
                allowed=np.ones((m,N),bool)
                allowed[ids,group%N]=False
                allowed[j,c[:,:2]]=False
                for rank in ranks[t//2].T:
                    a=np.where(allowed)[1].reshape(m,-1)[ids,rank]
                    opts.append(a)
                    allowed[ids,a]=False
                opts=np.stack(opts,1)
                c[:,2]=links[u,:,2]
                assert np.all((opts==c[:,2:]).any(1))
                if t:
                    prev=x[t-1].reshape(m,128)[:,-32:]
                    choices=prev[offset[:,None]+3*opts]
                    sim=np.zeros((m,8))
                    for lag in range(-4,5):
                        ix=np.arange(max(0,-lag),min(32,32-lag))
                        left=prev[:,ix+lag]
                        right=choices[:,:,ix]
                        left-=left.mean(1,keepdims=True)
                        right-=right.mean(2,keepdims=True)
                        denom=np.linalg.norm(left,axis=1)[:,None]*np.linalg.norm(right,axis=2)
                        z=np.divide(np.einsum('mi,mki->mk',left,right),denom,out=np.zeros_like(denom),where=denom>0)
                        sim=np.maximum(sim,abs(z))
                    check(sim[opts==c[:,2:]],sim.max(1))
                else:np.testing.assert_array_equal(c[:,2],opts[:,0])
            np.testing.assert_array_equal(c,links[u])
            addr=offset[:,None]+3*c
            frame=x[t]
            win=np.lib.stride_tricks.sliding_window_view(frame,4,axis=2)[:,:,:121]
            if mode=='Informed':old=truth[t] if t>=S else I
            w=solve(private)
            d=solve(contacts)
            d[:,:,:5]-=solve(contacts[...,[0,1,2,3,4,9],:][...,[0,1,2,3,4,9]])
            r=solve(top)

            def forecast(W,h):
                inp=(W@frame).reshape(m,128)
                z=np.lib.stride_tricks.sliding_window_view(inp,4,axis=1)[:,:h]
                a=np.concatenate([np.ones((m,h,1)),z],axis=2)
                l=(a@w[...,None])[...,0]
                corr=(d[:,:,:5]@a.swapaxes(1,2))+(z[addr]@d[:,:,5:,None])[...,0]
                y=inp[:,7:7+h]
                p=l+(corr*r[:,:,None]).sum(1)
                return W.swapaxes(1,2)@p.reshape(n,3,h),y-l,corr,a,z[addr],y,p-y

            pre=forecast(old,29)
            post=old
            if mode in LEARN:
                # Reconstruct sensitivities by passing each raw component through the live linear coefficients.
                base=pre[6][:,:25]
                X=np.empty((m,4,25,3))
                for k in range(3):
                    rows=win[:,k,:25]
                    h=rows[group]
                    own=(h@w[:,1:,None])[...,0]
                    main=(d[:,:,1:5]@h.swapaxes(1,2))*r[:,:,None]
                    X[:,0,:,k]=own+main.sum(1)-frame[group,k,7:32]
                    X[:,1:,:,k]=(rows[addr//3]@d[:,:,5:,None])[...,0]*r[:,:,None]
                which=np.column_stack([ids,addr])
                apply=lambda p:(X@p[which,: ,None])[...,0]
                oldrows=old.reshape(m,3)
                initial=base[:,None,:]-apply(oldrows)
                def route(a):
                    outgoing=np.zeros_like(a[:,0])
                    for h in range(3):np.add.at(outgoing,addr[:,h],a[:,h+1])
                    if mode=='Own':return a[:,0]
                    if mode=='Shuffle':outgoing=outgoing.reshape(n,3,-1)[perm[t]].reshape(outgoing.shape)
                    return a[:,0]+outgoing
                def cost(p):
                    # Shuffle redirects a function of the recipient's candidate,
                    # so substitute the destination's proposal before summing errors.
                    dummy=apply(p)
                    if mode=='Shuffle':
                        dest=np.argsort(perm[t])
                        at_recipient=p.reshape(n,3,3)[dest].reshape(m,3)
                        dummy[:,1:]=apply(at_recipient)[:,1:]
                    return route(((initial+dummy)**2).sum(2)[:,:,None])[:,0]
                orig=cost(oldrows)
                if mode=='Sign':proposal=-oldrows
                else:
                    H=route(outer(X))+np.eye(3)
                    v=oldrows-route(X.swapaxes(2,3)@initial[...,None])[...,0]
                    theta=np.linalg.solve(H,v[...,None])[...,0].reshape(n,3,3)
                    L,_,V=np.linalg.svd(theta)
                    proposal=(L@V).reshape(m,3)
                altcost=cost(proposal)
                if mode=='Sign':use=2*altcost<orig
                else:use=np.repeat(2*altcost.reshape(n,3).sum(1)<orig.reshape(n,3).sum(1),3)
                estimate=np.where(use[:,None],proposal,oldrows).reshape(n,3,3)
                check(estimate,maps[u])
                np.testing.assert_allclose(np.stack([orig,altcost],1),evidence[u].reshape(m,2),rtol=2e-6,atol=1e-6,err_msg=f"{mode} {t}")
                post=maps[u]
                check(post@post.swapaxes(1,2),I)
            p,err,corr,a,z,y,_=forecast(post,121)
            p[:,:,:29]=pre[0]
            err[:,:29]=pre[1]
            corr[:,:,:29]=pre[2]
            def validate(pred,loss,sample):
                diff=((pred-frame[:,:,7:])**2).sum(1)
                check(np.stack([diff[:,:29].sum(1),diff[:,29:].sum(1)],1),loss[u])
                check(pred[:,:,Q],sample[u])
            validate(p,savedloss,savedsample)
            if dense:
                seq=np.concatenate([win[group,None],win[addr//3]],1)
                xx=seq.transpose(0,3,1,2,4).reshape(m,121,48)
                vec=np.concatenate([np.ones((m,121,1)),xx,y[:,:,None]],2)
                forecastV=(vec[:,:,:49]@solve(G)[...,None])[...,0].reshape(n,3,121)
                validate(forecastV,vl,vs)
                G=.8*G+outer(vec)
            if not frozen:
                factor=0 if mode=='Recent' and t>=79 else .8
                private=factor*private+outer(np.concatenate([a,y[:,:,None]],2))
                contacts=factor*contacts+outer(np.concatenate([np.broadcast_to(a[:,None],(m,3,121,5)),z,np.broadcast_to(y[:,None,:,None],(m,3,121,1))],3))
                top=factor*top+outer(np.concatenate([corr,err[:,None]],1).swapaxes(1,2))
                score=(.95*score+(corr*(2*err[:,None]-corr)).mean(2))*.5
            old=post
        return dict(old=old,links=c,scores=score,private=private,contacts=contacts,top=top,dense=G)

    warm=part(init,raw,None,0,79,'pre_Direct_','Direct',True)
    recent=part(copy.deepcopy(warm),raw,None,79,80,'last_Direct_','Recent')
    common=part(warm,raw,None,79,80,'last_Direct_','Direct',True)
    for mode in METHODS[:-1]:
        if mode in ('Locked','Repair'):stable=locked
        else:
            stable=part(copy.deepcopy(recent if mode=='Recent' else common),raw,None,80,96,mode+'_',mode,mode=='Direct')
            if mode=='Direct':locked=stable
        for c in CONDITIONS:
            x=(alt if c in ('World','Both') else raw).copy()
            orientations=np.concatenate([orientation(a,c) for a in items],1)
            x[S:]=orientations.swapaxes(2,3)@x[S:]
            truth=np.concatenate([np.broadcast_to(I,(S,*I.shape)),orientations])
            part(copy.deepcopy(stable),x,truth,96,128,c+'_'+mode+'_',mode,mode=='Direct')


if __name__=='__main__':
    for case in ([sys.argv[1]] if len(sys.argv)>1 else CASES):
        for j in range(0,20,4):
            replay([load(s,case) for s in SEEDS[j:j+4]])
            print(case,j,'forecasts, evidence and selections verified',flush=True)
