from audit import *
import json
z=json.loads((BASE/'summary.json').read_text())
r=json.loads((BASE/'swap.json').read_text())
draw=np.random.default_rng(896).choice(np.arange(12),size=(20000,12))
def verify(rec,x):
    same(rec['values'],x)
    same([rec[i] for i in ['mean','lo','hi','median','wins','worst','seed']],
         [x.mean(),*np.percentile(x[draw].mean(1),[2.5,97.5]),np.median(x),sum(x>0),x.min(),x.argmin()])
def recursive(v):
    if isinstance(v,dict):
        if 'values' in v:verify(v,np.array(v['values']))
        else:
            for e in v.values():recursive(e)
    elif isinstance(v,list) and isinstance(v[0],dict):
        for e in v:recursive(e)
recursive(z);recursive(r)
for w in W:
    key=str(w);group=z[key]
    records=[[load(4*k+2*W.index(w)+o) for o in range(2)] for k in range(12)]
    def stack(n):return np.stack([[u[n] for u in p] for p in records]).astype('d')
    loss=stack('loss')
    for name,sites in [('far',[0]),('near',[6]),('ring',range(16)),('other',[i for i in range(16) if i not in [0,6]]),('text',range(16)),('ink',range(16))]:
        tab=group[name];nat=name in ('text','ink')
        size=64 if nat else 128
        def view(a):
            b=a.reshape(12,2,a.shape[2],3,192,16)[...,sites].mean(-1)
            if not nat:return b[...,:128].mean(1)
            o=int(name=='ink')
            return np.stack([b[:,o^(j%2),:,j,128:] for j in range(3)],axis=2)
        y=view(loss);m=y.sum((-1,-2))/(3*(64*size-1))
        same(np.array(tab['mse']),m.mean(0))
        for i,s in enumerate(NAMES[:7 if nat else 8]):
            verify(tab['gains'][s],100*(m[:,6]-m[:,i])/m[:,6])
            verify(tab['diff'][s],100*(m[:,i]-m[:,0])/m[:,6])
        for j in range(3):
            u=y[:,:,j]
            v=np.add.reduceat(u,np.arange(0,size,size//16),axis=-1).mean(0)
            same(np.array(tab['curves'])[j],v/np.r_[[size*4]*15,size*4-1])
            for window,seg in [('early',slice(2)),('late',slice(-32,None)),('all',slice(None))]:
                e=u[:,:,seg].sum(-1)
                verify(tab['visit'][window][j],100*(e[:,6]-e[:,0])/e[:,6])
        if name in ('far','near'):
            e=view(stack('null')).sum((-1,-2))
            verify(tab['null'],100*(e[:,1]-e[:,0])/e[:,1])
    ef=stack('eff').sum((1,3))[...,:5]/(2*3*7167)
    same(ef.mean(0),group['intervention'])
    for t,u in zip(('selected','unused','short'),ef[:,0,:,4].T):verify(group['tests'][t],u)
    verify(group['tests']['difference'],ef[:,0,0,4]-ef[:,0,1,4])
    raw=np.array(r[key]['raw'])
    for j,label in enumerate(('all','disagree')):
        mse=raw[:,j];rec=r[key][label]
        same(mse.mean(0),rec['mse'])
        for i,n in enumerate(('swap','next','flip'),1):
            verify(rec[n]['cost'],mse[:,i,0]-mse[:,0,0])
            verify(rec[n]['saved'],mse[:,0,1]-mse[:,i,1])
            verify(rec[n]['gap'],mse[:,i,1]-mse[:,0,0])
    # Audit the swap counterfactual on seed zero by jointly replaying four full worlds.
    for o in range(2):
        inp=world(0,o);x,ref,lag,pol=inp
        _,_,_,_,full=compute(0,w,0,inp,True)
        n=w+1;mat=full[:,:,0,:-2].reshape(NB,16,2,n,n)
        totals=np.zeros((2,4,2));num=np.zeros(2)
        for b in range(NB):
            if b==0:h=np.zeros((4,16,w))
            for t in range(64):
                ix=b*64+t;v=np.tile(x[ix],(4,1));v[3,12]*=-1
                idx=(v>=0).astype(int);idx[1,12]^=1;idx[2,13]^=1
                # With no remerging, each tick affects the next endpoint only along
                # one path. Reset to the live state immediately before the cue site.
                h[1:,12]=h[0,12]
                h[2,13]=h[0,13]
                q=mat[b,np.arange(16),idx]
                out=(q@np.concatenate((v[...,None],h),axis=2)[...,None])[...,0]
                h=np.roll(out[:,:,1:],1,axis=1)
                if t<8 or lag[ix]<0:continue
                p=out[:,0,0]*full[b,0,0,-2]+full[b,0,0,-1]
                y=x[ix+1,0]
                alt=y*x[ix-8,8]*x[ix-7,9]
                for seg in range(1+int(y!=alt)):
                    totals[seg]+=(p[:,None]-[y,alt])**2;num[seg]+=1
        if o==0:first=totals/num[:,None,None]
        else:same((first+totals/num[:,None,None])/2,raw[0])
        assert num[0]==3*7167 and num[1]==r[key]['changes'][o]
print('All score estimates and intervals matched. Independent swap replay matched at both widths and orders.')
