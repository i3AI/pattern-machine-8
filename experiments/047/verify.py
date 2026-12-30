"""Recompute counterfactual residuals and fit all forecasts directly from histories."""
from run import *


def check(x,y):
    np.testing.assert_allclose(x,y,rtol=2e-7,atol=2e-8)


def solve(g):
    return np.linalg.solve(g[...,:-1,:-1]+np.eye(g.shape[-1]-1),g[...,:-1,-1:])[...,0]


def outer(v):
    return v.swapaxes(-1,-2)@v


def replay(items,case,observe=None):
    seeds=[int(a['seed']) for a in items]
    cfg=[config(seed) for seed in seeds]
    m=len(items)*N
    i=np.arange(m)
    j=i[:,None]
    off=i//N*N
    cat=lambda k:np.concatenate([a[k] for a in cfg])
    get=lambda k:np.concatenate([a[k] for a in items],1)
    x=get('raw').astype(float)
    check(x,np.take_along_axis(world.physical(seeds,case,False),cat('layout').reshape(1,-1,N,1),axis=2).reshape(x.shape))
    partners=cat('partner')+off
    known=(cat('known')+off)[:,None]
    assert np.all(known[known[:,0],0]==i)
    assert (partners!=i).sum()==12*len(items)
    assert np.all(known[:,0][partners!=i]==partners[partners!=i])
    probes={w:np.concatenate([a[w] for a in cfg],1)+off[:,None] for w in ('12','36')}
    for w,v in probes.items():
        assert np.all(v!=j) and np.all(v//int(w)==j//int(w))
        for a in v:
            assert np.all(a[a,np.arange(3)]==j)
        cycle=int(w)-1
        sequence=v.transpose(1,0,2).reshape(m,-1)
        assert np.all(np.diff(np.sort(sequence[:,:cycle],axis=1),axis=1)>0)
        assert np.all(sequence[:,cycle:]==sequence[:,:-cycle])
    x[96:112]=x[96:112]*cat('c')[:,None]+x[96:112,partners]*cat('s')[:,None]
    ranks=np.concatenate([a['ranks'] for a in cfg],1)
    eye=(i,np.ones(m),np.zeros(m))
    state=(eye,np.column_stack([cat('first'),i%N]),np.zeros((m,3)),np.zeros((m,6,6)),np.zeros((m,3,10,10)),np.zeros((m,4,4)))

    def part(state,b,e,method,frozen=False):
        key=('Pre' if b==0 else ('Frozen' if frozen else 'Live')+'_'+method)+'_'
        ref=lambda k:get(key+k)
        links=ref('links').astype(int)
        loss,samples=ref('loss'),ref('sample')
        if method!='Direct':
            pairs,cs,gains=ref('pair')+off,ref('cs'),ref('gain')
        old,c,score,private,contacts,top=state
        for t in range(b,e):
            u=t-(0 if b==0 else 96 if frozen else 80)
            if not frozen and t%2==0:
                if t:
                    order=np.argsort(-score,axis=1,kind='stable')[:,:2]
                    for a in [score,c,contacts]:
                        a[:,:2]=a[j,order]
                        a[:,2]=0
                allowed=np.ones((m,N),bool)
                allowed[i,i%N]=False
                allowed[j,c[:,:2]]=False
                opts=[]
                for rank in ranks[t//2].T:
                    q=np.where(allowed)[1].reshape(m,-1)[i,rank]
                    opts.append(q)
                    allowed[i,q]=False
                opts=np.stack(opts,1)
                c[:,2]=links[u,:,2]
                assert np.all((opts==c[:,2:]).any(1))
                if not t:check(c[:,2],opts[:,0])
                else:
                    prev=x[t-1,:,-32:]
                    choices=prev[off[:,None]+opts]
                    sim=np.zeros((m,8))
                    for lag in range(-4,5):
                        ix=np.arange(max(0,-lag),min(32,32-lag))
                        left=prev[:,ix+lag]
                        right=choices[:,:,ix]
                        left-=left.mean(1,keepdims=True)
                        right-=right.mean(2,keepdims=True)
                        denom=np.linalg.norm(left,axis=1)[:,None]*np.linalg.norm(right,axis=2)
                        sim=np.maximum(sim,abs(np.divide(np.einsum('mi,mki->mk',left,right),denom,out=np.zeros_like(denom),where=denom>0)))
                    check(sim[opts==c[:,2:]],sim.max(1))
            check(c,links[u])
            addr=off[:,None]+c
            w=solve(private)
            d=solve(contacts)
            d[:,:,:5]-=solve(contacts[...,[0,1,2,3,4,9],:][...,[0,1,2,3,4,9]])
            r=solve(top)
            frame=x[t]
            def evaluate(mapping,h):
                pair,co,si=mapping
                v=co[:,None]*frame+si[:,None]*frame[pair]
                z=np.lib.stride_tricks.sliding_window_view(v,4,axis=1)[:,:h]
                a=np.concatenate([np.ones((m,h,1)),z],2)
                base=(a@w[...,None])[...,0]
                corr=(d[:,:,:5]@a.swapaxes(1,2))+(z[addr]@d[:,:,5:,None])[...,0]
                p=base+(corr*r[:,:,None]).sum(1)
                y=v[:,7:7+h]
                return co[:,None]*p-si[:,None]*p[pair],y-base,corr,a,z[addr],y
            new=eye
            if method!='Direct':
                opts=known if method=='Known' else np.column_stack([probes[method[-2:]][t-80],old[0]])
                # Intercept + two derivatives from direct substitution into every residual.
                pred,_,_,a,_,y=evaluate(eye,25)
                res=pred-y
                z=a[:,:,1:]
                own=w[:,1:]+(r[:,:,None]*d[:,:,1:5]).sum(1)
                A=(z@own[:,:,None])[...,0]-y
                B=(z[opts]@own[:,None,:,None])[...,0]-y[opts]
                gram=outer(np.stack(np.broadcast_arrays(A[:,None],B,(res-A)[:,None]),-1))
                if not method.startswith('Own'):
                    for k in range(3):
                        source=addr[:,k]
                        f=r[:,k,None]*d[:,k,5:]
                        A=(z[source]@f[:,:,None])[...,0]
                        B=(z[opts[source]]@f[:,None,:,None])[...,0]
                        np.add.at(gram,source,outer(np.stack(np.broadcast_arrays(A[:,None],B,(res-A)[:,None]),-1)))
                J=np.diag([1.,-1.,1.])
                g=gram+J@gram[opts,np.arange(opts.shape[1])]@J
                row=np.linalg.solve(g[:,:,:2,:2]+np.eye(2),(np.array([1.,0.])-g[:,:,:2,2])[...,None])[...,0]
                norm=np.linalg.norm(row,axis=2,keepdims=True)
                row=np.where(norm>0,row/np.maximum(norm,1e-200),[1.,0.])
                test=np.concatenate([row,np.ones((*opts.shape,1))],2)
                newcost=np.einsum('nki,nkij,nkj->nk',test,g,test)
                oldcost=np.array([1.,0.,1.])@g@np.array([1.,0.,1.])
                gain=np.divide(oldcost-newcost,oldcost,out=np.zeros_like(newcost),where=oldcost>0)
                gain[opts==j]=0
                if method.startswith('Veto'):gain[opts==partners[:,None]]=0
                np.testing.assert_allclose(gain,gains[u],rtol=2e-5,atol=2e-5)
                slot=gain.argmax(1)
                best=np.where(gain.max(1)>.5,opts[i,slot],i)
                pick=np.where(best[best]==i,best,i)
                check(pick,pairs[u])
                check(np.where((pick!=i)[:,None],row[i,slot],[1.,0.]),cs[u])
                check(cs[u,pick],cs[u]*[1.,-1.])
                check(np.linalg.norm(cs[u],axis=1),np.ones(m))
                new=(pick,*cs[u].T)
            before=evaluate(old,29)
            pred,err,corr,a,z,y=evaluate(new,121)
            pred[:,:29],err[:,:29],corr[:,:,:29]=before[:3]
            if observe is not None and 96<=t<112:observe(frozen,method,t,pred-frame[:,7:])
            sq=(pred-frame[:,7:])**2
            check(np.stack([sq[:,:29].sum(1),sq[:,29:].sum(1)],1),loss[u])
            check(pred[:,Q],samples[u])
            if not frozen:
                private=.8*private+outer(np.concatenate([a,y[:,:,None]],2))
                contacts=.8*contacts+outer(np.concatenate([np.broadcast_to(a[:,None],(m,3,121,5)),z,np.broadcast_to(y[:,None,:,None],(m,3,121,1))],3))
                top=.8*top+outer(np.concatenate([corr,err[:,None]],1).swapaxes(1,2))
                score=(.95*score+(corr*(2*err[:,None]-corr)).mean(2))*.5
            old=new
        return old,c,score,private,contacts,top

    common=part(state,0,80,'Direct')
    anchor=part(copy.deepcopy(common),80,96,'Direct')
    part(copy.deepcopy(anchor),96,128,'Direct')
    for method in METHODS:
        if method!='Direct':part(copy.deepcopy(common),80,128,method)
        part(copy.deepcopy(anchor),96,128,method,True)


if __name__=='__main__':
    for case in ([sys.argv[1]] if len(sys.argv)>1 else CASES):
        for j in range(0,20,4):
            replay([load(s,case) for s in SEEDS[j:j+4]],case)
            print(case,j,'verified',flush=True)
