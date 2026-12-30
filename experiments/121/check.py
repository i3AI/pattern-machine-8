from precheck import *
import json
def verify(i):
    a=load(i);n=cfg(i)[1];x=world(i);t=cut(i);ns=n//2-1
    assert a['examples'].shape==(9,65,n)
    close(a['input'],x[a['time']]);close(a['target'],x[a['time']+1])
    close(a['examples'][6],0)
    assert ((a['gains']>=0)&(a['gains']<=1)).all()
    c=np.zeros((len(a['products'])+1,ns,2))
    for b,v in enumerate(a['products']):c[b+1]=(3*c[b]+v/32)/4
    c=c[:-1]
    g=a['gains']
    r=lambda z:np.clip(z[...,0]/np.where(z[...,1]==0,1,z[...,1]),0,1)
    close(g[:,0],r(c));close(g[:,2],np.tile(r(c.sum(1))[:,None],(1,ns)))
    for s in groups_all(n):close(g[:,1,s],np.tile(r(c[:,s].sum(1))[:,None],(1,s.stop-s.start)))
    sh=rng(i,81);close(g[:,3],np.stack([row[sh.permutation(ns)] for row in g[:,0]]))
    close(g[:,4],1);close(g[:,5,:-1],0);close(g[:,5,-1],1)
    for k,at in enumerate(a['time']):
        b=at//32;h=b*32;j=k//5
        T=a['sampleT'][k];A=matrix(T,n)
        f=proposal(x[h:h+32],T,a['sampleW'][k],a['memory'][k])
        lab=x[h+1:h+33]@A
        ids=np.minimum(ns-1,np.arange(n)//2)
        def pooled(Y):
            z=Y.reshape(len(Y),-1,2).sum((0,2))
            return np.r_[z[:-2],z[-2:].sum()]
        for Y,q in [(lab*f,0),(f**2,1)]:
            close(pooled(Y),a['products'][b,:,q])
            if h+32==t[j+1]:close(pooled(Y[-1:]),a['crossing'][j,:,q])
        p=(g[b][:,ids,None]*f.T).transpose(0,2,1)@A.T
        close(p[:,at-h],a['examples'][:6,k])
        err=p-x[h+1:h+33]
        close((err**2).sum((1,2)),a['levels'][:,b].sum(1))
        if h+32==t[j+1]:err=err[:,:31]
        close((err**2).sum((1,2)),a['loss'][:6,b])
        if j in CONTROL:
            Q=frames(i,j)[1]
            close(((err@Q.T)**2).sum(1),a['axes'][:6,b,:len(Q)])
    out={}
    for j in (0,2,10,11,12):
        h=t[j+1];s=slice(h//32-256,h//32)
        y=x[h-8191:h]
        loss=a['loss'][:,s].sum(1)
        close((y*y).sum(),loss[6])
        d={'net':((y*y).sum()-loss)/8191,'diff':(loss-loss[0])/8191}
        pr=a['products'][s].copy();pr[-1]-=a['crossing'][j]
        q=g[s].transpose(1,0,2)
        term=(q*(2*pr[:,:,0]-q*pr[:,:,1])).sum(1)/8191
        close(term.sum(1),d['net'][:6])
        d['remove root']=term[:,-1];d['remove 1']=term[:,:n//4].sum(1)
        if j in (10,11):
            low=q[:,:,:n//4];mask=active(i,j)
            d['select']=low[:,:,mask].mean((1,2))-low[:,:,~mask].mean((1,2))
        else:
            ax=a['axes'][:,s,:2].sum((1,2))/16382
            d['diff top']=ax-ax[0]
        out[VISITS[j]+' late']=d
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
        print(n,'gains, sampled forecasts, decomposition, primary scores and estimates verified',flush=True)
if __name__=='__main__':main()
