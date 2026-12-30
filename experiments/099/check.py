from score import *
def same(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=0)
def inspect(i,m):
    k,o,d=config(i)
    x,bank,eps=world(k,o,d)
    pred,dp,pick,stats,log=compute(k,d,(x,bank,eps),m,True)
    z=load(i)
    same(pred[z['t']][:,SITES],z['p'][m])
    loss=(pred-x[1:])**2;loss[64*CUT[1:]-1]=0
    same(loss.reshape(NB,64,16).sum(1),z['loss'][m])
    t0=64*42+7
    xx=x.copy();xx[t0:]*=-1
    same(compute(k,d,(xx,bank,eps),m,n=43)[0][:t0],pred[:t0])
    ar=np.arange(16);old=1 if m==6 else 5
    blocks=sorted(set([0,41,177,212,256,425,500,512,698]+list(np.where(stats[:-1,3]>0)[0][:4])))
    for b in blocks:
        t=64*b;u=log[b,:,:164];h=log[b,:,164:]
        q=u[:,:162].reshape(16,2,9,9);a=u[:,162];bias=u[:,163]
        data=x[t:t+65]
        def simulate(op,obs,start):
            state=start.copy();p=[];ins=[];out=[]
            qm=op[:,:162].reshape(16,2,9,9)
            for v in obs:
                inp=state.copy();inp[:,old:]=np.roll(state[:,old:],1,0);inp[:,0]=v
                state=(qm[ar,(v>=0).astype(int)]@inp[:,:,None])[:,:,0]
                ins.append(inp);out.append(state)
                p.append(op[:,162]*state[:,0]+op[:,163])
            return np.array(ins),np.array(out),np.array(p)
        r,v,p=simulate(u,data[:-1],h)
        same(p,pred[t:t+64]);same(v[-1],log[b+1,:,164:])
        err=data[1:]-p
        gg=np.zeros_like(v);rr=np.zeros_like(v);cc=np.zeros_like(v)
        for j in range(63,-1,-1):
            mat=q[ar,(r[j,:,0]>=0).astype(int)]
            gg[j,:,0]=a*err[j];rr[j,:,0]=a*eps[t+j];cc[j,:,0]=a*a
            if j:
                for w in [gg,rr]:
                    y=np.einsum('sij,si->sj',mat,w[j])
                    y[:,old:]=np.roll(y[:,old:],-1,0) if m!=4 else 0
                    w[j-1]=y
                lam=(mat[:,:,1:]**2*cc[j,:,:,None]).sum((1,2))/8
                cc[j-1,:,1:old]=lam[:,None];cc[j-1,:,old:]=np.roll(lam,-1)[:,None]
        g=np.stack([np.einsum('tsi,tsj,ts->sij',gg,r,(r[...,0]>=0)==j) for j in [0,1]],1)
        if m==3:g[:,0]+=g[:,1];g[:,1]=g[:,0]
        if m==5:g[:]=0
        g=g/np.maximum(64,2*np.linalg.norm(g,axis=(-1,-2),keepdims=True))
        rot=g@q.swapaxes(-2,-1)
        omega=.1*(rot-rot.swapaxes(-1,-2))
        normal=u.copy()
        normal[:,:162]=np.linalg.solve(np.eye(9)-omega,(np.eye(9)+omega)@q).reshape(16,-1)
        normal[:,162]+=.2*np.clip((v[:,:,0]*err).mean(0),-.5,.5)
        normal[:,163]+=.2*np.clip(err.mean(0),-.5,.5)
        nxt=normal.copy()
        if m in SELECT:
            best=np.zeros(16);date=np.full(16,-1)
            for s in list(range((17*k+11)%79,b,79))[-8:]:
                op=log[s,:,:164];q0=op[:,:162].reshape(16,2,9,9)
                alt=(q0[ar,(r[:,:,0]>=0).astype(int)]@r[...,None])[...,0]
                value=.5*(err**2-(data[1:]-(op[:,162]*alt[:,:,0]+op[:,163]))**2)
                delta=alt[:,:,1:]-v[:,:,1:]
                value+=(delta*gg[:,:,1:]).sum(-1)
                value-=.5*((delta**2*cc[:,:,1:]).sum(-1) if m==1 else (delta*rr[:,:,1:]).sum(-1)**2)
                score=value.sum(0);date[score>best]=s;best=np.maximum(best,score)
            date[best<=np.log(128)]=-1
            same(date,pick[b,:,0]);same(best,pick[b,:,1])
            ix=ar[date>=0];nxt[ix]=log[date[ix],ix,:164]
            chosen=u.copy();chosen[ix]=nxt[ix]
            replay=simulate(chosen,data[:-1],h)[2]
            same(.5*(err**2-(replay-data[1:])**2).sum(),stats[b,1])
            alt=simulate(normal,x[t+64:t+128],v[-1])[2]
            actual=pred[t+64:t+128]
            same(.5*((alt-x[t+65:t+129])**2-(actual-x[t+65:t+129])**2).sum(),stats[b+1,2])
        same(log[b+1,:,:164],nxt)
        if m in FLIP and b in [177,425,698]:
            # Re-run all candidate sign flips for two sampled origins from scratch.
            for pos in [0,7]:
                end=OBS[pos];src=16-d+int(data[end-2,14]<0)
                for j,site in enumerate([src,33-2*d-src]):
                    for wait in range(10):
                        origin=end-16+site-wait
                        alt=data[origin:end+1].copy()
                        alt[0,site]*=-1
                        pv=simulate(u,alt,v[origin-1])[2]
                        same(pv[-1,0]-p[end,0],dp[b,pos,j,wait])
    print('Independent',i,NAMES[m],flush=True)
def verify():
    z=json.load(open(BASE/'summary.json'))
    draws=np.random.default_rng(899).choice(12,(20000,12),replace=True)
    def check(v,g):
        same(v,g['values']);same(v.mean(),g['mean'])
        same(np.percentile(v[draws].mean(1),[2.5,97.5]),[g['lo'],g['hi']])
    runs=[load(i) for i in range(48)]
    for d in [4,8]:
        for label in ['2','6','Short','Start','Switch','Return','Ring','Controlled','Text','Ink']:
            s=z[f'{d}-{label}']
            scores=[];flips=[]
            for i,u in enumerate(runs):
                k,o,dd=config(i)
                if dd!=d:continue
                visits={'2':[0,512] if not o else [256],'6':[256] if not o else [0,512],
                    'Short':[0,256,512],'Ring':[0,256,512],'Controlled':[0,256,512],
                    'Text':[192+256*o],'Ink':[448-256*o],'Start':[0],'Switch':[256],'Return':[512]}[label]
                n=64 if label in ('Text','Ink') else 192
                a=u['loss'].mean(-1) if label in ('Ring','Text','Ink') else u['loss'][:,:,6 if label=='Short' else 0]
                scores.append(np.mean([a[:,j:j+n] for j in visits],0))
                if label in ('2','6'):
                    flips.append(np.mean([u['flip'][:,j+160:j+192].astype(float).mean(1) for j in visits],0))
            for key,l,r in [('first',0,1),('early',1,8),('late',n-32,n),('all',0,n)]:
                m=np.array(scores)[:,:,l:r].sum(2).reshape(12,2,10).mean(1)/(64*(r-l)-int(r==n))
                same(s[key]['mse'],m.mean(0))
                for j,g in enumerate(s[key]['diff']):check(m[:,j]-m[:,0],g)
            if flips:
                p=np.array(flips).reshape(12,2,4,2,10,2).mean(1);w=int(label)
                same(s['effect'],p.mean(0))
                check(p[:,0,0,w,1]-p[:,0,0,8-w,1],s['timing'][0])
                check(p[:,0,0,w,1]-p[:,0,1,w,1],s['timing'][1])
                check(p[:,0,0,w,0]-np.max(p[:,0,0,np.arange(10)!=w,0],1),s['timing'][2])
    print('All prediction intervals, timing contrasts and cell means checked')
if __name__=='__main__':
    for i in (0,3):
        for m in range(7):inspect(i,m)
    verify()
