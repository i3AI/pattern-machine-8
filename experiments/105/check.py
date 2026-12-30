from score import *
from generator import check as verify_world
import itertools

def close(a,b,atol=2e-11):np.testing.assert_allclose(a,b,atol=atol,rtol=1e-10)
def guard(i):
    k,n=cfg(i);x,start=world(i)
    x=x[:257].copy()
    fire=schedule(i,256)[2][0]
    for m in range(5):
        for t in [0,64,int(np.flatnonzero(fire[:,14])[0])+1]:
            original=x.copy();mut=x.copy()
            mut[t:]=-mut[t:]
            _,s=train(m,original,start,fire,np.array([t]))
            _,other=train(m,mut,start,fire,np.array([t]))
            np.testing.assert_array_equal(s,other)
            for j in range(7):
                a=question(x,np.array([t]),4,j)
                changed=x.copy()
                changed[t,a[2]::16]*=-1
                if a[3]>=0:changed[t,a[3]::16]*=-1
                if j>=2:changed[t+1:]*=-1
                else:changed[t+7:]*=-1
                b=question(changed,np.array([t]),4,j)
                np.testing.assert_array_equal(a[0],b[0])
                np.testing.assert_array_equal(ask(m,s,*a),ask(m,other,*b))
def forward(m,state,raw):
    n=len(state);w=state[:,:162].reshape(n,2,9,9)
    h=state[:,164:].copy()
    for y in raw:
        u=h.copy();u[:,0]=y;u[:,5:]=np.roll(h[:,5:],1,axis=0)
        z=(w[:,0]@u[...,None])[:,:,0]
        if m!=4:z[:,0]=abs(z[:,0])
        h=(w[:,1]@z[...,None])[:,:,0]
    return h[:,0]*state[:,162]+state[:,163]
def jacobian(m,state,raw,site,e):
    n=len(state);w=state[:,:162].reshape(n,2,9,9)
    h=state[:,164:].copy();delta=np.zeros_like(h);kink=False
    for tick,y in enumerate(raw):
        u=h.copy();u[:,0]=y;u[:,5:]=np.roll(h[:,5:],1,axis=0)
        d=delta.copy();d[:,0]=0;d[:,5:]=np.roll(delta[:,5:],1,axis=0)
        if tick==0:d[site,0]=1
        z=(w[:,0]@u[...,None])[...,0];q=(w[:,0]@d[...,None])[...,0]
        if m!=4:
            kink |= np.any((z[:,0]==0)&(q[:,0]!=0))
            q[z[:,0]<0,0]*=-1;z[:,0]=abs(z[:,0])
        h=(w[:,1]@z[...,None])[...,0];delta=(w[:,1]@q[...,None])[...,0]
    return state[e,162]*delta[e,0],kink
def replay(i):
    k,n=cfg(i);x,start=world(i);s=load(i);first,_,fire=schedule(i)
    fire=fire[0].copy();indices=np.array([0,4,63,200,465])
    for m in range(5):
        p,snap=train(m,x,start,fire,s['origin'][indices])
        np.testing.assert_array_equal(p[s['t']][:,[0,6,14]],s['p'][m])
        # Check the sparse hook against the unchanged training functions.
        actual=np.empty_like(p)
        if m==0:
            call('local104',[n,T,2],fire,x,start,None,actual,np.zeros((NB,10)),None,None)
        elif m<=3:
            call('learn103',[n,T,[0,0,4,5][m]],fire,x,start,actual,None,None)
        elif n==16:
            call('unit100',[1,NB,4],x,start[:,:162].copy(),np.full(T,-1,'i'),actual,None,None,None)
        else:actual=p
        np.testing.assert_array_equal(p,actual)
        for state,index in zip(snap,indices):
            d=8 if 160<=index<320 else 4
            t=int(s['origin'][index])
            for j in range(7):
                raw,end,a,b=question(x,np.array([t]),d,j)
                for g in sorted(set([0,n//16-1])):
                    e=(16*(g+1))%n if end==0 else 16*g+6
                    rec=s['cases'][m,index,g,j]
                    data=raw[0].copy()
                    close(forward(m,state,data)[e],rec[0])
                    for site,jj in ((a,1),(b,4)):
                        if site<0:continue
                        def value(v):
                            data2=data.copy();data2[0,g*16+site]=v
                            return forward(m,state,data2)[e]
                        if j!=6:close([value(1),value(-1)],rec[jj+1:jj+3])
                        # Finite difference on one site, unlike the parallel probes.
                        expected,kink=jacobian(m,state,data,16*g+site,e)
                        close(expected,rec[jj])
                        if kink:
                            assert t==0
                        else:
                            h=1e-7
                            close((value(h)-value(-h))/(2*h),rec[jj],atol=2e-7)
        print('Checked model',i,m,flush=True)
def manual(s):
    # Enumerate intervened world outcomes for both signs of the goal.
    x,y,c,z,u,v,_,_=s['label'].transpose(2,0,1)
    f=z*np.where(c>0,x,y)
    raw=s['cases'];mask=x!=y
    vals=[]
    for k in (0,1):
        def slope(q,j=1):
            return (raw[...,q,j+1]-raw[...,q,j+2])/2 if k else raw[...,q,j]
        recovery=.5*(1+np.sign(z*slope(0))*c)
        src=sel=short=0
        for goal in (-1,1):
            def reward(sign,plus,minus):
                return np.where(sign>0,(plus==goal)*1.,np.where(sign<0,(minus==goal)*1.,.5*((plus==goal)*1.+(minus==goal))))
            sel+=reward(np.sign(goal*slope(2)),f*x,f*y)/2
            l,r=slope(4),slope(4,4)
            led=np.where(c>0,f,f*y);other=np.where(c>0,f*x,f)
            ra=reward(goal*l,led,np.where(c>0,-f,f*y))
            rb=reward(goal*r,other,np.where(c>0,f*x,-f))
            src+=np.where(abs(l)>abs(r),ra,np.where(abs(r)>abs(l),rb,(ra+rb)*.5))/2
            short+=reward(goal*raw[...,6,1],u*v,-u*v)/2
        own=queries(s)
        for j,name in enumerate(['First','Long','Return']):
            for h,b in [('early',slice(160*j,160*j+32)),('late',slice(160*j+32,160*j+160))]:
                q=np.stack([recovery[:,b][:,mask[b]].mean(1),sel[:,b][:,mask[b]].mean(1),src[:,b].mean((1,2)),short[:,b].mean((1,2))],-1)
                close(q,own[name+' '+h][k][:,:4])
                if k==0 and h=='late' and j!=1:vals.append(q)
    return np.mean(vals,0)
def verify():
    z=json.loads((BASE/'summary.json').read_text())
    sample=np.random.default_rng(915).choice(12,(20000,12),replace=True)
    for j,n in enumerate(['16','80']):
        records=[]
        for i in range(j,24,2):
            s=load(i)
            old=BASE.parent/'105-before-guard'/'runs'/path(i).name
            if old.exists():
                with np.load(old) as prior:
                    for key in set(s)-{'cases'}:np.testing.assert_array_equal(s[key],prior[key])
            records.append(manual(s))
        arr=np.stack(records)
        v=z[n]['probe']['Primary']
        for idx,key in enumerate(KEYS[:4]):
            for m in range(5):
                a=arr[:,m,idx];lo,hi=np.percentile(a[sample].mean(1),[2.5,97.5])
                b=v[key][m];close([a.mean(),lo,hi],[b[k] for k in ('mean','lo','hi')])
if __name__=='__main__':
    for i in (0,1):
        guard(i);replay(i)
    verify()
    print('All chronology, action and interval checks passed')
