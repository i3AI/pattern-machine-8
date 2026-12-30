from precheck import *
import json

def bottom(a,x,n):
    # No hierarchy, no projection or exterior measurements. Refit every local
    # block from raw observations in isolation, including the crossing labels.
    W=np.zeros((n//4,4,9));C=np.zeros(n//4);V=C.copy()
    last=np.zeros(n);count=0;worst=0.
    for b in range(len(a['gains'])):
        l=b*32;X=x[l:l+32];Y=x[l+1:l+33].reshape(32,-1,4)
        f,F=raw_local(X,last,W);f=f.reshape(32,-1,4)
        g=np.clip(C/np.where(V==0,1,V),0,1)
        out=f*g[:,None]
        worst=max(worst,np.max(abs(a['gains'][b,:n//4]-g)))
        while count<len(a['time']) and a['time'][count]//32==b:
            close(out[a['time'][count]%32].ravel(),a['examples'][1,count])
            close(W,a['sampleW'][count,:n].reshape(W.shape))
            count+=1
        C=.75*C+(Y*f).sum((0,2))/128
        V=.75*V+(f*f).sum((0,2))/128
        W+=.12*np.clip(np.einsum('tij,tik->ijk',Y-f,F)/32,-1,1)
        last=X[-1]
    assert worst<1e-10 and count==len(a['time'])

def verify(i):
    a=load(i);x=world(i);n=len(x[0]);t=cut(i);ns=n//2-1
    assert len(a['time'])==75 and (a['examples'][6]==0).all()
    assert np.isfinite(a['products']).all() and a['identity']<1e-9
    close(x[a['time']],a['input']);close(x[a['time']+1],a['target'])
    cv=np.zeros((len(a['gains'])+1,ns+1,2))
    for b,v in enumerate(a['products']):cv[b+1]=.75*cv[b]+v/128
    c,v=cv[:-1].transpose(2,0,1);close(np.clip(c/np.where(v==0,1,v),0,1),a['gains'])
    bottom(a,x,n)
    for k,l in enumerate(a['time']):
        T=a['sampleT'][k];A,H=operators(T,n);idx=k//5
        u,last,prop,target=a['signals'][k]
        close(u[:-4],np.concatenate([x[l]@a0 for a0 in A]))
        close(last[:n],x[l-1] if l else 0.)
        F=np.column_stack([u[:-4].reshape(-1,4),last[:-4].reshape(-1,4),np.ones(ns)])
        close((a['sampleW'][k].reshape(ns+1,4,9)@np.vstack([F,F[-1]])[:,:,None]).ravel(),prop)
        g=a['gains'][l//32];c=prop*np.repeat(g,4)
        total=np.zeros(n);unit=np.zeros(n)
        for j,(s,h) in enumerate(zip(layers(n),H)):
            sl=slice(4*s.start,4*s.stop)
            close(target[sl],(x[l+1]-total)@h)
            if j==len(H)-1:close(total,a['examples'][7,k])
            total+=h@c[sl];unit+=h@prop[sl]
            if j==0:
                close(total,a['examples'][1,k])
                close(target[-4:],(x[l+1]-total)@H[-1])
                close(total+H[-1]@c[-4:],a['examples'][2,k])
        close(total,a['examples'][0,k]);close(unit,a['examples'][8,k])
    d=contributions(a,i)
    out={}
    for j in [0,2,10,11,12,13,14]:
        h=t[j+1];sl=slice(h//32-256,h//32);y=x[h-8191:h]
        losses=a['loss'][:,sl].sum(1)
        close(np.square(y).sum(),losses[6])
        z={'net':(losses[6]-losses)/8191,'diff':(losses-losses[0])/8191}
        if j in CONTROL:
            Q=frames(i,j)[1]
            if j>=13:
                X=x[h-8192:h-1];H,L=dynamics(i,j)
                noise=rng(i,j).normal(size=(32768,n))
                close(y-X@H.T,noise[-8191:]@L.T)
            ax=a['axes'][:,sl,:2].sum((1,2))
            close(((y@Q.T)**2).sum(),ax[6])
            z['diff top']=(ax-ax[0])/16382
            z['diff complement']=z['diff']-2*z['diff top']
        out[VISITS[j]+' late']=z
    return out
def main():
    z=json.loads((BASE/'summary.json').read_text())
    ids=np.random.default_rng(924).choice(12,(20000,12))
    for s,n in enumerate([8,32,128]):
        rows=[verify(i) for i in range(s,36,3)]
        for w,d in rows[0].items():
            for k in d:
                for m,b in enumerate(np.array([r[w][k] for r in rows]).T):
                    ref=z[str(n)][w][k][m]
                    close(b,ref['values'])
                    close(np.quantile(b[ids].mean(1),[.025,.975]),[ref['lo'],ref['hi']])
                    close([b.mean(),np.median(b),b.min()],[ref['mean'],ref['median'],ref['worst']])
        print(n,'standalone Bottom, samples, physical gains, intervals and worlds verified',flush=True)
if __name__=='__main__':main()
