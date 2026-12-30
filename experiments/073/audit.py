"""Reconstruct fits, retained sets, decisions, scores and interventions independently."""
from score import *
tab=json.loads((BASE/'summary.json').read_text())
extra=json.loads((BASE/'withdraw.json').read_text())
def eq(a,b):
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
def check_fit(x,y,beta):
    # Batches of features and labels, with optional extra indices for slots.
    p=x.shape[-1]
    xx=x.reshape(96,-1,p);yy=y.reshape(96,-1)
    g=xx.transpose(0,2,1)@xx
    b=xx.transpose(0,2,1)@yy[...,None]
    for i in range(1,96):
        g[i]+=.8*g[i-1];b[i]+=.8*b[i-1]
    chol=np.linalg.cholesky(g[:-1]+np.eye(p))
    z=np.linalg.solve(chol.transpose(0,2,1),np.linalg.solve(chol,b[:-1]))
    eq(beta[0],0);eq(z[...,0],beta[1:])

def check(s,n,d,b,a):
    r=read(s,n,d,b);donor=read(s,n,1-d,b);k=n//4
    i=np.arange(N);batch=i//64
    y=a['target'];x=a['content'];tags=a['tag']
    context=a['context'];past=np.vstack([np.zeros((2,2)),context])
    history=np.column_stack((past[1:-1],past[:-2]))
    for j in range(2):check_fit(history,context[:,j],r['cw'][:,j])
    f=np.einsum('tji,ti->tj',r['cw'][batch],history)
    eq(f,r['forecast'])
    def feature(c):
        return np.stack([np.ones((N,n))]+[tags[:,:,j]*c[:,l,None] for j in range(2) for l in range(2)],axis=-1)
    base=feature(f);rec=feature(past[1:-1]);late=feature(np.vstack([np.zeros(2),f[:-1]]))
    keys=a['key'];q=a['request']
    eq(np.linalg.norm(keys,axis=2),1);eq(np.linalg.norm(q,axis=1),1)
    corr=(keys@q[...,None])[...,0]
    keep=r['keep'];eq(keep.sum(2),k)
    def choose(score):
        # Verify set by cut value among non-exploration candidates. Only
        # block one has exact ties, resolved by the supplied random ranking.
        reserved=a['ties']>=n-k//4
        v=np.where(reserved,np.inf,score)
        cut=np.partition(v,n-k,axis=1)[:,n-k,None]
        out=v>cut
        equal=(v==cut)
        remaining=k-out.sum(1)
        rank=np.where(equal,a['ties'],-1)
        lim=np.sort(rank,axis=1)[i,-remaining]
        return out|(equal&(rank>=lim[:,None]))
    def retrieve(saved):
        eligible=np.where(saved,corr,-1)
        j=eligible.argmax(1)
        return np.where(eligible[i,j]>=.65,j,-1)
    def priority(design,weights):
        return choose((design@weights[batch,:,None])[...,0])
    wins=[];pred=np.zeros((N,12,8));v=np.zeros((N,8,5))
    for j in range(9):
        design=rec if j==3 else late if j==4 else base
        if j<5:saved=priority(design,r['pw'][:,j])
        if j==5:saved=a['ties']>=n-k
        if j==6:
            z=a['signed'];saved=z>=np.sort(z,axis=1)[:,-k,None]
        if j==7:saved=np.ones((N,n),bool)
        if j==8:saved=priority(base,donor['pw'][:,0])
        if j!=7:np.testing.assert_array_equal(saved,keep[:,min(j,7)])
        w=retrieve(saved);wins.append(w)
        eq(w,r['win'][:,j]);value=x[i,w]*(w>=0)[:,None]
        inp=base[i,w]
        beta=(donor['rw'][:,0] if j==8 else r['rw'][:,j])
        coef=(inp*beta[batch]).sum(1)
        eq(coef,r['gain'][:,j])
        pred[:,j if j!=8 else 11]=coef[:,None]*value
        if j==0:
            old=(inp*r['rw'][32,0]).sum(1)
            eq(old[2048:],r['old'][2048:]);eq(r['old'][:2048],0)
            pred[2048:,10]=old[2048:,None]*value[2048:]
        if j<8:check_fit(value[...,None]*inp[:,None]/np.sqrt(8),y/np.sqrt(8),beta)
        if j<5:
            a0,a1=np.nonzero(saved)
            retained=x[a0,a1];g=np.zeros((N,k))
            if j==2:
                follow=x[(a0+1)%N,0]
                g=((follow**2-(follow-retained)**2).mean(1)).reshape(N,k)
            else:
                taught=(a1==w[a0])
                if j!=1:
                    taught=taught*((y[a0]**2-(y[a0]-retained)**2).mean(1))
                g=taught.reshape(N,k)
            check_fit(design[a0,a1].reshape(N,k,5),g,r['pw'][:,j])
    dense=(q[:,None,:]@(keys.transpose(0,2,1)@x))[:,0]
    check_fit(dense[...,None]/np.sqrt(8),y/np.sqrt(8),r['dw'][:,None])
    pred[:,8]=dense*r['dw'][batch,None]
    eq(pred,predictions(a,r))
    losses=((pred-y[:,None])**2).mean(2)
    key=DOM[d]+str(n)
    z=tab[key][['Ordered','Shuffled'][b]]
    eq((a['signed'][i,a['requested']]>0),a['signal'])
    groups={'Life':i,'Useful':i[a['signal']],'Independent':i[~a['signal']]}
    for name,ii in zip(['Start','Swap','Return'],np.split(i,3)):
        groups[name]=ii;groups[name+'Early']=ii[:256];groups[name+'Late']=ii[-1024:]
    for name,ii in groups.items():
        out=z[name]['raw'];m=losses[ii].mean(0)
        eq(out['count'][s-87300],len(ii))
        w=np.stack(wins,1)[ii]
        u=a['requested'][ii,None]
        for col,val in [('mse',m),('saving',100-100*m/m[9]),('kept',keep[ii,:,u[:,0]].mean(0)*100),('hit',(w==u).mean(0)*100),('false',((w>=0)&(w!=u)).mean(0)*100)]:
            eq(out[col][s-87300],val)
    if not b:
        with np.load(BASE/'withdraw'/path(s,n,d,b).name) as alt:
            ed=[]
            for j in range(3):
                p=donor['pw'][:,0].copy();wt=donor['rw'][:,0].copy()
                if j!=1:p[32:]=p[32]
                if j!=0:wt[32:]=wt[32]
                win=retrieve(priority(base,p));gain=(base[i,win]*wt[batch]).sum(1)
                eq(alt['win'][:,j],win);eq(alt['gain'][:,j],gain)
                ed.append(((x[i,win]*(gain*(win>=0))[:,None]-y)**2).mean(1))
            for name in ('StartLate','SwapLate','ReturnLate'):
                m=np.column_stack([*ed,losses[:,[11,5,9]]])[groups[name]].mean(0)
                eq(100*(1-m/m[-1]),extra[key][name]['raw'][s-87300])
if __name__=='__main__':
    j=int(sys.argv[1]);s=SEEDS[j%16];n=SIZES[j//16]
    for d in range(2):
        a=draw(s,n,d)
        for index in np.split(np.arange(N),3):eq(np.sort(a['order'][index]),index)
        for b in range(2):check(s,n,d,b,reorder(a,b))
    print(s,n,'verified',flush=True)
