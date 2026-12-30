"""Independent causal replay of all fits, offers, interventions and ground-truth scoring."""
from score import *


def check(a,b):
    np.testing.assert_allclose(a,b,atol=2e-9,rtol=1e-10)


def solve(g):
    return np.linalg.solve(g[...,:-1,:-1]+np.eye(g.shape[-1]-1),g[...,:-1,-1:])[...,0]


def replay(items):
    m=N*len(items)
    i=np.arange(m)
    j=i[:,None]
    own=i%N
    start=i-own
    get=lambda k:np.concatenate([a[k] for a in items],1)
    cfg=[settings(int(a['seed'])) for a in items]
    raw=get('raw').astype(float)
    world=np.concatenate([raw[:S],get('world')])
    truth=get('truth')
    ranks=np.concatenate([c['ranks'] for c in cfg],1)
    donor=np.hstack([c['donor'] for c in cfg])+start
    for a,c in zip(items,cfg):
        np.testing.assert_array_equal(a['truth'][S]<0,c['mask'])
        np.testing.assert_array_equal(np.bincount(c['layout'][c['mask']]//12),[2,2,2])
        assert np.all(a['truth'][:S]==1) and np.all(a['truth'][R:]==1)
        if str(a['case'])=='Traffic':
            assert np.all((2*a['raw']+2).sum(1)==57)
            assert np.all((2*a['world']+2).sum(1)==57)
    first=np.vstack([c['first'] for c in cfg])
    init=dict(c=np.column_stack([first,own]),sign=np.ones(m),score=np.zeros((m,3)),
              private=np.zeros((m,6,6)),edge=np.zeros((m,3,10,10)),upper=np.zeros((m,4,4)))

    def part(state,method,x,t0,t1,prefix,orientation):
        c,sg,g,private,edge,upper=[state[key] for key in ('c','sign','score','private','edge','upper')]
        ref={k:get(prefix+k) for k in ['sign','links','personal','incoming','sample','loss']}
        windows=np.lib.stride_tricks.sliding_window_view(x,4,axis=2)[:,:,:121]
        for t in range(t0,t1):
            b=t-t0
            if t%2==0:
                if t:
                    best=np.argsort(-g,axis=1,kind='stable')[:,:2]
                    c[:,:2]=c[j,best]
                    g[:,:2]=g[j,best]
                    edge[:,:2]=edge[j,best]
                    g[:,2]=0
                    edge[:,2]=0
                np.testing.assert_array_equal(ref['links'][b,:,:2],c[:,:2])
                possible=np.ones((m,N),bool)
                possible[i,own]=False
                possible[j,c[:,:2]]=False
                opts=[]
                for rank in ranks[t//2].T:
                    a=np.nonzero(possible)[1].reshape(m,-1)[i,rank]
                    opts.append(a)
                    possible[i,a]=False
                opts=np.stack(opts,1)
                chosen=ref['links'][b,:,2]
                assert np.all((opts==chosen[:,None]).any(1))
                if t:
                    prior=x[t-1,:,-32:]
                    z=prior[start[:,None]+opts]
                    score=np.zeros((m,8))
                    for lag in range(-4,5):
                        idx=np.arange(max(0,-lag),min(32,32-lag))
                        left=prior[:,idx+lag]
                        right=z[:,:,idx]
                        left-=left.mean(-1,keepdims=True)
                        right-=right.mean(-1,keepdims=True)
                        den=np.linalg.norm(left,axis=-1)[:,None]*np.linalg.norm(right,axis=-1)
                        val=np.divide(np.einsum('mi,mji->mj',left,right),den,out=np.zeros_like(den),where=den>0)
                        score=np.maximum(score,abs(val))
                    check(score[opts==chosen[:,None]],score.max(1))
                else:np.testing.assert_array_equal(chosen,opts[:,0])
                c[:,2]=chosen
            np.testing.assert_array_equal(c,ref['links'][b])
            if method=='Informed':sg=orientation[t]
            addr=start[:,None]+c
            me=windows[t]
            peers=me[addr]
            y=x[t,:,7:]
            ww=solve(private)
            wd=solve(edge)
            wd[:,:,:5]-=solve(edge[...,[0,1,2,3,4,9],:][...,[0,1,2,3,4,9]])
            u=solve(upper)
            def issue(me_sign,peer_sign,n):
                a=np.concatenate([np.ones((m,n,1)),me[:,:n]*me_sign[:,None,None]],2)
                z=peers[:,:,:n]*peer_sign[:,:,None,None]
                d=(a@wd[:,:,:5].swapaxes(1,2)).swapaxes(1,2)+(z@wd[:,:,5:,None])[...,0]
                l=(a@ww[...,None])[...,0]
                d*=me_sign[:,None,None]
                l*=me_sign[:,None]
                v=l+(d*u[:,:,None]).sum(1)
                return v,l,d
            v,l,d=issue(sg,sg[addr],29)
            def cost(v):return ((v[:,:25]-y[:,:25])**2).sum(1)
            orig=cost(v)
            personal=np.column_stack([orig,cost(issue(-sg,sg[addr],25)[0])])
            incoming=np.zeros_like(personal)
            for h in range(3):
                ps=sg[addr].copy()
                ps[:,h]*=-1
                alt=cost(issue(sg,ps,25)[0])
                incoming[:,0]+=np.bincount(addr[:,h],weights=orig,minlength=m)
                incoming[:,1]+=np.bincount(addr[:,h],weights=alt,minlength=m)
            check(personal,ref['personal'][b])
            check(incoming,ref['incoming'][b])
            if method not in ('Direct','Informed'):
                votes=personal+incoming
                if method=='Shuffle':votes=personal+incoming[donor[t]]
                if method=='Remote':votes=incoming
                if method=='Own':votes=personal
                sg=sg*np.where(votes[:,1]<.5*votes[:,0],-1,1)
            np.testing.assert_array_equal(sg,ref['sign'][b])
            pred,local,delta=issue(sg,sg[addr],121)
            pred[:,:29]=v
            local[:,:29]=l
            delta[:,:,:29]=d
            residual=y-local
            sq=(y-pred)**2
            check(np.column_stack([sq[:,:29].sum(1),sq[:,29:].sum(1),(residual**2).sum(1)]),ref['loss'][b])
            check(np.column_stack([pred[:,Q],local[:,Q]]),ref['sample'][b])
            g=.5*(.95*g+(delta*(2*residual[:,None]-delta)).mean(2))
            a=np.concatenate([np.ones((m,121,1)),me*sg[:,None,None],y[:,:,None]*sg[:,None,None]],2)
            p=np.broadcast_to(a[:,None],(m,3,121,6))
            z=np.concatenate([p[:,:,:,:5],peers*sg[addr,None,None],p[:,:,:,5:]],3)
            private=.8*private+a.swapaxes(1,2)@a
            edge=.8*edge+z.swapaxes(2,3)@z
            if method!='Fixed':
                inputs=np.concatenate([delta,residual[:,None]],1)
                upper=.8*upper+inputs@inputs.swapaxes(1,2)
        return dict(c=c,sign=sg,score=g,private=private,edge=edge,upper=upper)

    clean=np.ones_like(truth)
    warm=part(init,'Direct',raw,0,80,'pre_',clean)
    for method in METHODS:
        state=part(copy.deepcopy(warm),method,raw,80,S,method+'_',clean)
        for h,condition in enumerate(CONDITIONS):
            sign=truth if h%2 else clean
            observations=(world if h>=2 else raw)*sign[:,:,None]
            part(copy.deepcopy(state),method,observations,S,T,condition+'_'+method+'_',sign)


def ambiguity():
    r=np.random.default_rng(845)
    p,v=r.normal(size=(2,12))
    q,w=-p,-v
    for _ in range(128):
        force,noise=r.normal(size=(2,12))*.02
        step=lambda a,b,f:.975*b+.19*(np.roll(a,1)+np.roll(a,-1)-2*a)-.03*a+f
        v=step(p,v,force)
        w=step(q,w,-force)
        p+=v;q+=w
        np.testing.assert_array_equal(-(p+noise),q-noise)


def audit(case):
    for j in range(0,20,4):
        items=[load(s,case) for s in SEEDS[j:j+4]]
        assert all(a['case']==case and a['seed']==s for s,a in zip(SEEDS[j:j+4],items))
        replay(items)
        print(case,j,'all evidence, links and forecasts verified',flush=True)


if __name__=='__main__':
    ambiguity()
    for c in ([sys.argv[1]] if len(sys.argv)>1 else CASES):audit(c)
