from precheck import *
import json
z=json.loads((BASE/'summary.json').read_text())
draw=np.random.default_rng(924).choice(12,(20000,12))
def stat(key,n,j,a):
    for m,b in enumerate(a.T):
        r=z[str(n)][VISITS[j]+' late'][key][m]
        close(r['values'],b);close(r['mean'],np.mean(b))
        close([r['lo'],r['hi']],np.quantile(b[draw].mean(-1),[.025,.975]))
        assert r['wins']==int(np.sum(b>0))
def check(i):
    a=load(i);x,_=world(i);n=x.shape[1];bounds=cut(i)
    W=a['links'].astype(int)
    assert np.all(np.sort(W,axis=-1)==np.arange(2*n))
    for sl in layers(n):
        l,h=2*sl.start,2*sl.stop
        assert np.all(np.sort(W[:,:,l:h],axis=-1)==np.arange(l,h))
    assert (W[1]==np.arange(2*n)).all()
    plan=np.zeros_like(W[0,:-1,:n])
    for ix,m in enumerate([0,3,4]):
        t=a['tests'][ix];v=t.argmin(-1)
        winner=(v[...,0]==v[...,1])&((t==t.min(-1,keepdims=True)).sum(-1)==1).all(-1)
        act=np.zeros_like(plan);act[:,n//2:n-1]=winner*v[...,0]
        for j,r in enumerate(act):close(move(n,W[m,j],r),W[m,j+1])
        if ix==0:plan=traffic(i,act)
    for j,r in enumerate(plan):close(move(n,W[2,j],r),W[2,j+1])
    for sl in layers(n):
        d=W[:,:-1,2*sl.start:2*sl.stop]!=W[:,1:,2*sl.start:2*sl.stop]
        close(d[0].sum(-1),d[2].sum(-1))
    for j in range(len(VISITS)):
        l,h=bounds[j:j+2]//512
        assert (W[5,l:h,:n]==np.argsort(perm(i,j))).all()
    for m in range(6):
        for j,t in enumerate(a['time']):
            s=t//32*32
            prev=channels(x[s-1:s],a['maps'][m,(s-1)//512],W[m,(s-1)//512],3)[0] if s else np.zeros(2*n)
            p,q=forward(x[s:s+32],prev,a['samplemaps'][m,j],W[m,s//512])
            close(p[t-s],a['examples'][m,j]);close(q[t-s],a['cutexamples'][m,j])
            close(((p-x[s+1:s+33])**2).sum(),a['levels'][m,s//32].sum())
    out=[]
    for j in [0,2]:
        end=bounds[j+1];l=(end-8192)//32;h=end//32
        Q=frames(i,j)[1];P=frames(i,j)[0]
        close(P@Q.T,np.zeros((2,2)))
        close(Q@Q.T,np.eye(2))
        for m in range(6):
            close(a['loss'][m,l:h-1],a['levels'][m,l:h-1].sum(1))
            # verify final block as projected into the moving true frame
            s=end-32;L=W[m,s//512]
            prev=channels(x[s-1:s],a['maps'][m,s//512],L,3)[0]
            p,q=forward(x[s:s+32],prev,a['samplemaps'][m,5*j+4],L)
            for u,key in [(p,'axes'),(q,'cutaxes')]:
                close(((Q@(u[:-1]-x[s+1:end]).T)**2).sum(1),a[key][m,h-1])
        scores=a['axes'][:,l:h].sum((1,2))/16382
        cost=a['cutaxes'][:,l:h].sum((1,2))/16382-scores[:6]
        purity=[]
        for wires in W[:,l//16:h//16]:
            vals=[]
            for L in wires:
                ids=[2*n-4]
                while ids[0]>=n:ids=[u for r in ids for u in L[2*(r-n):2*(r-n)+2]]
                z=(perm(i,j)[ids]<n//2).mean()
                vals.append(max(z,1-z))
            purity.append(np.mean(vals))
        out.append([scores,scores-scores[0],cost,purity])
    return out
for j,n in enumerate([8,32,128]):
    q=[check(i) for i in range(j,36,3)]
    for v in [0,1]:
        for r,k in enumerate(['top','diff top','cut top','purity']):
            stat(k,n,2*v,np.array([a[v][r] for a in q]))
    print(n,'verified edits, sampled forecasts, interventions, primary estimates and intervals',flush=True)
