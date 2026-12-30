"""Independent vectorized reconstruction, plus all-run accounting."""
from run import *
import json
def check(a,b,eps=3e-6):
    np.testing.assert_allclose(a,b,rtol=0,atol=eps)
def manual(a,c,x,o,mode,length):
    edges,init,noise,perms=c
    n=len(edges)
    def unit(z):
        z=z.copy()
        if mode==6:z[:,1]=0
        if mode==7:z[:,2]=0
        return z/np.linalg.norm(z,axis=1)[:,None]
    code=unit(init)
    prev=m=p=np.zeros(n)
    W=np.zeros((n,{4:11,5:3}.get(mode,7)))
    losses=[];pairs=[];record=[]
    for t in range(length):
        if t%64==0:
            shadow=m
            proposal=unit(code+noise[t//64]/4)
            diff=[]
        obs=np.tile(x[t],n//8)
        base=np.column_stack([np.ones(n),obs,prev])
        if mode in [3,4,5]:
            m=obs
            if mode==4:
                if t==0: smooth=np.zeros(n)
                smooth=smooth+(obs-smooth)*.2
        else:
            m=np.tanh((code*np.column_stack([obs,p,m])).sum(1))
            shadow=np.tanh((proposal*np.column_stack([obs,p,shadow])).sum(1))
        if mode!=5:base=np.column_stack([base,m[edges]])
        if mode==4:base=np.column_stack([base,smooth[edges]])
        raw=(base*W).sum(1)
        p=raw.clip(-1,1)
        pairs.append([p[0],m[0]])
        target=np.tile(x[t+1],n//8)
        losses.append([np.mean((target-p)**2),np.mean((x[t+1]-p.reshape(-1,8).mean(0))**2)])
        if mode in [0,1,6,7]:
            altered=[]
            for j in range(4):
                tmp=base.copy()
                tmp[:,j+3]=shadow[edges[:,j]]
                alt=(tmp*W).sum(1).clip(-1,1)
                altered.append((target-p)**2-(target-alt)**2)
            diff.append(np.array(altered).T)
            if t%64==63:
                gain,mag=[np.bincount(edges.flatten(),weights=y.sum(0).flatten(),minlength=n) for y in [np.array(diff),np.abs(diff)]]
                record.append(np.column_stack([code,gain,mag]))
                vote=gain/(mag+1e-12)
                if mode==1:vote=vote[perms[t//64]]
                code=unit(code+(proposal-code)*vote[:,None])
        prev=obs
        W+=.12*base*((target-raw)/(1+(base**2).sum(1)))[:,None]
    check(a[f'loss{o}'][mode,:length],losses)
    check(a[f'ex{o}'][mode,:length],pairs)
    if mode==0:check(a[f'log{o}'][:len(record)],record,2e-5)

def audit():
    u=json.loads((BASE/'summary.json').read_text())
    b=np.random.default_rng(894).choice(range(12),(20000,12),replace=True)
    def verify(row,v):
        check(row['values'],v,1e-9)
        check([row[k] for k in ['mean','median','wins','slice','worst','lo','hi']],
            [v.mean(),np.median(v),sum(v>0),v.argmin(),v.min(),*np.quantile(v[b].mean(1),[.025,.975])],1e-9)
    growth={}
    assert len(list((BASE/'runs').glob('*.npz')))==36
    for n in SIZES:
        totals=[];returns=[]
        for k in range(12):
            a=load(k,n)
            c=settings(k,n)
            e,init,noise,perm=c
            check(e,a['edge'],0);check(init,a['init'],0)
            assert all(np.isfinite(v).all() for v in a.values())
            assert (perm!=np.arange(n)).all() and (np.sort(perm)==np.arange(n)).all()
            assert ((e>=0)&(e<n)).all() and all(len(set(row%8)|{i%8})==5 for i,row in enumerate(e))
            orders=[];rt=[]
            for o in (0,1):
                x=experience(k,o)
                with np.load(SOURCE) as src:
                    for j,block in enumerate(np.split(x,4)):
                        d=(j+o)%2
                        ref=src['ink' if d else 'text'][k,j//2*L:(j//2+1)*L]
                        if d:check(block*127.5+127.5,ref)
                        else:check(np.sum((block>0)*(2**np.arange(7,-1,-1)),axis=1),ref,0)
                z=a[f'log{o}'].astype(float)
                assert z.shape==(512,n,5) and np.all(abs(z[...,3])<=z[...,4])
                def normalize(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
                v=z[...,:3]; q=normalize(v+.25*noise)
                check(v[0],normalize(init))
                check(np.linalg.norm(v,axis=-1),1)
                check(v[1:],normalize(v+(q-v)*z[...,3:4]/(1e-12+z[...,4:5]))[:-1])
                loss=a[f'loss{o}'].astype(float)
                assert loss.shape==(8,32767,2) and loss.min()>=0 and loss.max()<=4
                assert np.all(loss[...,0]>=loss[...,1]-1e-6)
                if n==8:check(loss[...,0],loss[...,1])
                check(loss[5,:,0],loss[5,:,1])
                check(a[f'solo{o}'][:8191],loss[0,:8191],0)
                check(a[f'ex{o}'][0,:64],a[f'ex{o}'][2,:64],0)
                check(a[f'ex{o}'][3:6,:,1],np.tile(x[:-1,0],(3,1)))
                if k==0:
                    for i in range(8):manual(a,c,x,o,i,8320 if n==8 and o==0 else 256)
                    t=137
                    short=x[:t+2].copy();short[-1]*=-1
                    check(run(0,short,c)[1],a[f'ex{o}'][0,:t+1])
                ticks=np.arange(32767)
                rows=[];ret=[]
                for d in range(2):
                    mask=(ticks%8192!=8191)&((ticks//8192+o)%2==d)
                    assert mask.sum()==16382
                    rows.append(loss[:,mask,:].mean(1))
                    ret.append(loss[0,mask,0][-8191:])
                orders.append(rows);rt.append(ret)
            totals.append(np.mean(orders,axis=0))
            rr=[]
            for d,y in enumerate(np.mean(rt,axis=0)):
                solo=a[f'solo{d}'][-8191:,0].astype(float)
                rr.append([100*(1-y[w].mean()/solo[w].mean()) for w in (slice(128),slice(-512,None),slice(None))])
            returns.append(rr)
        for d in range(2):
            r=u[f'{n}-{d}']
            v=np.array(totals)[:,d]
            check(r['mse'],v.mean(0))
            check(np.mean(r['curve'],axis=1)@np.r_[[256]*31,255]/8191,v.mean(0)[:,0])
            for j,key in enumerate(['individual','ensemble']):
                for i,name in enumerate(NAMES[1:],1):
                    score=100*(v[:,i,j]-v[:,0,j])/v[:,i,j]
                    verify(r[key][name],score)
                    if i==2:
                        if n==8:growth[d,key]=score
                        if n==128:verify(u[f'grow-{key}-{d}'],score-growth[d,key])
            for j,key in enumerate(['early','late','all']):verify(r['return_vs_solo'][key],np.array(returns)[:,d,j])
        print(n,'checked',flush=True)
    z=json.loads((BASE/'rotation.json').read_text())
    for d in range(2):
        v=np.mean(z['loss'],axis=1)[:,:,d]
        for i,name in enumerate(['live','fixed','adjusted']):
            effect=(v[:,1]-v[:,0],v[:,3]-v[:,2],v[:,1]-v[:,0]-v[:,3]+v[:,2])[i]
            verify(z[f'{d}-{name}'],100*effect/v[:,0])
    print('36 jobs, 576 interleaved runs, 72 isolated, 288 replay arms and all comparisons verified')
if __name__=='__main__':audit()
