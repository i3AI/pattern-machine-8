"""Reconstruct decisions from factual inputs. Independent physical and motor checks."""
import sys
from run import *
from pm8.contact import fit


def close(x,y,tol=2e-7):
    np.testing.assert_allclose(x,y,rtol=tol,atol=tol)


def actual(c,w,eps,actions):
    # Single unbranched path, evaluated in tick order with no goal or alternate inputs.
    n=len(w)
    v=np.zeros(n)
    out=np.empty((D,8,n))
    forcing=actions.astype(float)@w.T
    for t in range(D):
        for j in range(8):
            u=forcing[t] if j>=3 else 0.
            if c=='Store':
                v=.84*v+.19*u+eps[t,j]
            else:
                q=np.rint(6*v+6)
                q+=(eps[t,j]<.5-.045*(q-6)+.22*u)*2-1
                v=(np.minimum(12,np.maximum(0,q))-6)/6
            out[t,j]=v
    return out


def histories(x):
    return np.pad(x,((0,0),(3,0)))[:,np.arange(x.shape[1]-1)[:,None]+np.arange(4)]


def update(g,x,y):
    z=np.concatenate((x,y[...,None]),axis=-1)
    return g*.8+z.swapaxes(-2,-1)@z


def reconstruct(a,c,n,path):
    s=int(a['seed'])
    act=a['act'][:,-1]
    x=np.zeros((2*n,D+1))
    x[:n,1:]=path.mean(1).T
    x[n:,:-1]=act.T
    h=histories(x)
    # Independently rebuild all slow slot fits and decisions.
    first,ranks=draw(s,c,n,1)
    p=np.column_stack([first[:n],np.zeros(n,int)])
    row=np.arange(n)[:,None]
    score=np.zeros((n,3))
    local=np.zeros((n,6,6))
    joint=np.zeros((n,3,10,10))
    mix=np.zeros((n,4,4))
    direct=np.zeros((n,n+6,n+6))
    idle=np.zeros((D,n))
    dj=np.zeros((D,n,n))
    db=np.zeros_like(idle)
    jac=np.zeros_like(dj)
    chosen=np.zeros_like(idle)
    ties=[]
    for b in range(D//32):
        if b%2==0:
            if b:
                order=np.argsort(-score,axis=1,kind='stable')[:,:2]
                wanted=a['link'][b,:,:2]
                for k in np.where((p[row,order]!=wanted).any(1))[0]:
                    pick=np.array([int(np.flatnonzero(p[k]==v)[0]) for v in wanted[k]])
                    diff=max(abs(score[k,order[k]]-score[k,pick]))
                    assert diff<1e-12
                    ties.append(diff)
                    order[k]=pick
                for u in (p,score,joint):
                    u[:,:2]=u[row,order]
                    u[:,2]=0
            available=np.ones((n,2*n),bool)
            available[row,p[:,:2]]=False
            np.fill_diagonal(available,False)
            p[:,2]=np.where(available)[1].reshape(n,-1)[np.arange(n),ranks[:n,b//2]]
        np.testing.assert_array_equal(p,a['link'][b])
        ix=np.arange(b*32,b*32+32)
        own=np.concatenate([np.ones((n,32,1)),h[:n,ix]],2)
        z=h[p[:,:,None],ix]
        y=x[:n,ix+1]
        inputs=np.concatenate([np.broadcast_to(own[:,None],(n,3,32,5)),z],3)
        # Regress again using a combined design for each contact.
        sub=[0,1,2,3,4,9]
        w=fit(joint)
        w[:,:,:5]-=fit(joint[:,:,sub][:,:,:,sub])
        private=np.einsum('bti,bi->bt',own,fit(local))
        delta=np.einsum('brti,bri->brt',inputs,w)
        reader=fit(mix)
        forecast=private+np.einsum('brt,br->bt',delta,reader)
        chosen[ix]=forecast.T
        slope=w[:,:,8]*reader*(p>=n)
        close(slope,a['slope'][b],1e-10)
        mat=np.zeros((n,2*n))
        mat[row,p]=slope
        jac[ix]=mat[:,n:]
        idle[ix]=forecast.T-act[ix]@mat[:,n:].T
        dw=fit(direct)
        close(dw,a['direct'][b],1e-10)
        dj[ix]=dw[:,5:]
        db[ix]=np.einsum('bti,bi->tb',own,dw[:,:5])
        dinputs=np.concatenate([own,np.broadcast_to(act[ix],(n,32,n))],2)
        direct=update(direct,dinputs,y)
        local=update(local,own,y)
        joint=update(joint,inputs,np.broadcast_to(y[:,None],delta.shape))
        mix=update(mix,delta.swapaxes(1,2),y-private)
        score=.5*(.95*score+((y-private)[:,None]**2-((y-private)[:,None]-delta)**2).mean(2))
    close(chosen,a['pred'][:,-1])
    return idle,jac,db,dj,chosen,len(ties),max(ties,default=0.)


def controls(a,c,n,path,eps,params,label=''):
    if label:
        t=R if label=='after' else J
        if label=='joint':
            goal=a['probes']*.7
            mask=np.ones_like(goal,bool)
        else:
            mask=np.vstack([np.eye(n,dtype=bool)]*2)
            goal=np.repeat([.7,-.7],n)[:,None]*mask
        idx=np.full(len(goal),t)
        reserve=np.zeros(len(goal),bool)
        label+='_'
    else:
        goal=a['goal']*.7
        mask=a['mask']
        idx=np.arange(D)
        reserve=a['explore']
    bb,jac,db,dj=[z[idx] for z in params[:4]]
    u=a[label+'act']
    def choose(b,f,m):
        # Compare exact predicted losses for changing one input, holding others idle.
        err=(goal-b)[:,:,None]
        plus=(((err-f)**2-err**2)*m[:,:,None]).sum(1)
        minus=(((err+f)**2-err**2)*m[:,:,None]).sum(1)
        return np.where(plus<0,1,np.where(minus<0,-1,0))
    want=choose(bb,jac,mask)
    one=np.argmax(abs(goal-bb)*mask,axis=1)[:,None]==np.arange(n)
    alt=np.stack([want,choose(bb,jac,one),want[:,np.arange(n)-1],0*want,a['random'][idx],
                  choose(db,dj,mask),np.where(reserve[:,None],a['random'][idx],want)],1)
    np.testing.assert_array_equal(alt,u)
    pred=bb[:,None]+np.einsum('bij,bmj->bmi',jac,u)
    pred[:,5]=db+np.einsum('bij,bj->bi',dj,u[:,5])
    close(pred,a[label+'pred'])
    effect=np.einsum('ij,bmj->bmi',a['W'],u)
    start=np.vstack([np.zeros(n),path[:-1,-1]])
    v=start[idx,None,:]
    out=np.zeros_like(pred)
    for j in range(8):
        drive=effect if j>=3 else 0.
        z=eps[idx,j,None]
        if c=='Store':v=.84*v+.19*drive+z
        else:
            q=np.rint(6*v+6)
            q=q+2*(z<.5-.045*(q-6)+.22*drive)-1
            v=(np.minimum(12,np.maximum(0,q))-6)/6
        out+=v/8
    close(out,a[label+'mean'])


def fast(s,c,n,a,path,chosen):
    x=np.zeros((2*n,8*D+1))
    x[:n,1:]=path.reshape(-1,n).T
    x[n:,:-1]=np.repeat(a['act'][:,-1].T,8,axis=1)
    f,_,links,_=population(x,2*n,draw(s,c,n,2))
    msg=np.repeat(chosen.T,8,1)
    delta=correct(x[:n],f[:n],[msg[:,:,None]])[:,:,0]
    # Check the correction against two separate readouts on completed batches.
    h=histories(x[:n])
    g=np.zeros((n,7,7))
    priv=np.zeros((n,6,6))
    for t in range(0,D*8,32):
        sl=slice(t,t+32)
        own=np.concatenate([np.ones((n,32,1)),h[:,sl]],2)
        inp=np.concatenate([own,msg[:,sl,None]],2)
        change=(inp@fit(g)[...,None]-own@fit(priv)[...,None])[...,0]
        close(change,delta[:,sl],1e-10)
        y=x[:n,t+1:t+33]-f[:n,sl]
        priv=update(priv,own,y)
        g=update(g,inp,y)
    forecasts=np.stack([f[:n],f[:n]+delta],2)
    loss=((forecasts-x[:n,1:,None])**2).reshape(n,D,8,2).sum((0,2))
    return loss,forecasts[:,::8].transpose(1,0,2)


def audit(s,c,n):
    a=load(s,c,n)
    assert a['seed']==s and all(np.isfinite(v).all() for v in a.values())
    for k,v in config(s,c,n).items():np.testing.assert_array_equal(a[k],v)
    assert np.all((a['W']!=0).sum(0)==2) and np.all((a['W']!=0).sum(1)==2)
    assert len(np.unique(a['probes'],axis=0))==(16 if n==4 else 128)
    assert a['mask'][:J].sum()==J and a['mask'][J:R].all() and a['mask'][R:].sum()==D-R
    for k in ['act','pred','mean']:
        assert a[k].shape==(D,7,n)
        np.testing.assert_array_equal(a[k][J],a['joint_'+k][0])
        for key,t in [('before',J),('after',R)]:
            if t==R:
                addr=a['mask'][t].argmax()
                j=addr+n*int(a['goal'][t,addr]<0)
                np.testing.assert_array_equal(a[k][t],a[key+'_'+k][j])
    eps=noise(s,c,n)
    path=actual(c,a['W'],eps,a['act'][:,-1])
    params=reconstruct(a,c,n,path)
    for label in ['','joint','before','after']:controls(a,c,n,path,eps,params,label)
    loss,sample=fast(s,c,n,a,path,params[4])
    np.savez_compressed(BASE/'runs'/f'{s}-{c}-{n}-feedback.npz',loss=loss,
                        sample=sample[[J-1,J,R-1,R]].astype('f4'),first=path[[J-1,J,R-1,R],0],
                        states=path[[J-2,J-1,R-2,R-1],-1],ties=params[5],maximum=params[6])
    print(s,c,n,params[5:],flush=True)


if __name__=='__main__':
    k=int(sys.argv[1])
    for s in SEEDS:audit(s,CASES[k//2],SIZES[k%2])
