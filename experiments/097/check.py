from diagnose import *
def same(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=0)
def verify_mode(m):
    k=4;i=2*k;x=world(k,0)
    z=load(i)
    pred,l,pk,st,log=compute(k,x,m,True)
    # Before an observation changes no earlier forecasts can change, including the previous block.
    x2=x.copy();x2[64*129+11:]*=-1
    same(compute(k,x2,m,n=130)[0][:64*129+11],pred[:64*129+11])
    idx=np.array([1,78,129,257,385,448,452,480,675,767,830])
    data=x[idx[:,None]*64+np.arange(65)]
    op=log[idx,:,:164]
    h=log[idx,:,164:]
    new,u,v,p,g=grad(op,h,data)
    same(p[:,:,SITES],pred[(idx[:,None]*64+np.arange(64))])
    same(v[:,-1],log[idx+1,:,164:])
    err=data[:,1:]-p
    same((err**2).sum(1),l[idx])
    q,a,b=parts(op)
    H=np.zeros((len(idx),16,8,8))
    lm=np.zeros_like(a)
    Ms=[];ls=[]
    for t in range(63,-1,-1):
        Ms.append(H.copy());ls.append(lm.copy())
        w=q[np.arange(len(idx))[:,None],np.arange(16),(u[:,t,:,0]>=0).astype(int)]
        A=w[:,:,1:,1:];c=w[:,:,0:1,1:]
        own=(c.swapaxes(-1,-2)@c)*(a*a)[...,None,None]
        lm=np.roll(np.trace(own+(A.swapaxes(-1,-2)@A)*lm[...,None,None],axis1=-2,axis2=-1)/8,-1,1)
        H=np.roll(own+A.swapaxes(-1,-2)@H@A,-1,1)
    Ms=np.stack(Ms[::-1],axis=1);ls=np.stack(ls[::-1],axis=1)
    for j,s in enumerate(idx):
        slots=list(range((17*k+11)%79,s,79))[-8:]
        best=np.zeros(16);choice=np.full(16,-1)
        joint=0
        for date in slots:
            old=log[date,:,:164]
            if m in [0,6]:
                oldp=fwd(old[None],h[j:j+1],data[j:j+1])[2]
                total=.5*((err[j]**2).sum()-((data[j,1:]-oldp)**2).sum())
                joint=max(joint,total)
            if m==5:continue
            if m==6:score=np.full(16,total)
            else:
                q0,a0,b0=parts(old)
                f=q0[np.arange(16),(u[j,:,:,0]>=0).astype(int)]
                y=np.einsum('tsij,tsj->tsi',f,u[j])
                d=y[:,:,1:]-v[j,:,:,1:]
                e=data[j,1:]-a0*y[:,:,0]-b0
                save=(err[j]**2-e**2)/2
                if m!=3:
                    r=g[j,:,:,1:]
                    H=Ms[j]
                    if m==4:r,H=np.roll(r,8,1),np.roll(H,8,1)
                    save+=np.sum(d*r,2)
                    if m in [0,4]:save-=np.einsum('tsi,tsij,tsj->ts',d,H,d)/2
                    if m==2:save-=ls[j]*(d*d).sum(2)/2
                if m==0 and date==slots[-1]:
                    # Exact explicit one-origin changes. Follow a single path of private gates.
                    for t,site in [(0,12),(29,8),(43,0),(63,4)]:
                        gain=(err[j,t,site]**2-e[t,site]**2)/2
                        state=y[t,site,1:]
                        for t1 in range(t+1,64):
                            addr=(site+t1-t)%16
                            xx=data[j,t1,addr]
                            alt=q[j,addr,int(xx>=0)]@np.r_[xx,state]
                            er=data[j,t1+1,addr]-a[j,addr]*alt[0]-b[j,addr]
                            gain+=(err[j,t1,addr]**2-er**2)/2
                            state=alt[1:]
                        same(gain,save[t,site])
                score=save.sum(0)
            choice[score>best]=date
            best=np.maximum(score,best)
        choice[best<=np.log(128)]=-1
        same(pk[s,:,1],best);same(pk[s,:,0],choice)
        curr=new[j].copy()
        take=np.where(choice>=0)[0]
        curr[take]=log[choice[take],take,:164]
        same(curr,log[s+1,:,:164])
        if m==0:
            same(joint,st[s,2])
            def replay(r):
                out=fwd(r[None],h[j:j+1],data[j:j+1])[2]
                return .5*((err[j]**2).sum()-((data[j,1:]-out)**2).sum())
            now=op[j].copy();sum1=0
            for ii in take:
                single=op[j].copy();single[ii]=now[ii]=curr[ii]
                sum1+=replay(single)
            same(sum1,st[s,4]);same(replay(now),st[s,5])
    print('independent',NAMES[m],flush=True)
def verify_scores():
    z=json.loads((BASE/'summary.json').read_text())
    draws=np.random.default_rng(897).choice(12,(20000,12),replace=True)
    a=np.stack([load(i)['loss'] for i in range(24)])
    for i in range(24):
        k,o=divmod(i,2)
        x=world(k,o)
        signs=np.random.default_rng([89700+k,20]).choice([-1.,1.],2)
        for j in [0,1,2,4,5,7,8,10,11]:
            start=64*CUT[j];length=64*(CUT[j+1]-CUT[j])
            r=np.random.default_rng([89700+k,j])
            base=r.choice([-1.,1.],(length+8,16))
            noise=np.where(r.random((length,2))<.1,-1,1)
            t=np.arange(8,length-1)
            d=x[start:start+length]
            delay=np.where(d[t-3,13]==1,6,5) if j in (2,5,11) else np.where(d[t-4,12]==(1 if j in (0,4,8) else -1),8,7)
            same(d[t+1,0],noise[t,0]*signs[0]*(-1 if j in (2,5,11) else 1)*d[t-delay,16-delay])
            same(d[t+1,6],noise[t,1]*signs[1]*d[t-2,4])
        with np.load(SOURCE) as src:
            for lab,raw in enumerate([np.unpackbits(src['text'][k])*2.-1,src['ink'][k].reshape(-1)/127.5-1]):
                ii=[3,12] if o==lab else [6,9]
                same(np.concatenate([x[CUT[j]*64:CUT[j+1]*64].flatten() for j in ii]),raw)
    for label,vis in [('Returns',[4,5,7,8,10,11]),('A+B',[4,7,8,10]),('C',[5,11]),('First',[0,1,2]),('Short',[4,5,7,8,10,11]),('Other',[4,5,7,8,10,11]),('Ring',[4,5,7,8,10,11]),('Controlled',[0,1,2,4,5,7,8,10,11]),('Text',[]),('Ink',[])]:
        sites=[0] if label in ('Returns','A+B','C','First') else [6] if label=='Short' else [i for i in range(16) if label!='Other' or i not in (0,6)]
        for win in ('first','early','late','all'):
            losses=[]
            for i in range(24):
                jj=vis or ([3,12] if i%2==int(label=='Ink') else [6,9])
                count=0;total=np.zeros(8)
                for j in jj:
                    l,r=CUT[j:j+2]
                    if win=='first':r=l+1
                    if win=='early':l,r=l+1,l+8
                    if win=='late':l=r-16
                    count+=(r-l)*64-int(win in ('late','all'))
                    total+=a[i,:,l:r][:,:,sites].sum((1,2))/len(sites)
                losses.append(total/count)
            m=np.array(losses).reshape(12,2,8).mean(1)
            res=z[label][win]
            same(res['mse'],m.mean(0))
            for key,arr in [('gains',100*(m[:,7:]-m)/m[:,7:]),('diff',100*(m-m[:,:1])/m[:,7:])]:
                for val,r in zip(arr.T,res[key]):
                    same(val,r['values'])
                    same(np.percentile(val[draws].mean(1),[2.5,97.5]),[r['lo'],r['hi']])
    print('All histories, windows and paired intervals checked')
if __name__=='__main__':
    for m in range(7):verify_mode(m)
    verify_scores()
