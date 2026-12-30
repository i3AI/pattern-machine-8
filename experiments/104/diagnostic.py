from run import *
import json
def close(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
def replay(i):
    # Reconstruct forward and complete reverse path for selected global windows.
    x,start=world(i);p,tape,w=oracle(x,start)
    n=len(start);s=load(i)
    np.testing.assert_array_equal(p,compute(5,x,start,schedule(i)[2][5])[0])
    for b in [0,33,95]:
        mat=w[b,:,:162].reshape(n,2,9,9)
        h=w[b,:,164:];a=w[b,:,162];bias=w[b,:,163]
        ticks=(CUT[1::2][b//32]-32+b%32)*64+np.arange(64)
        hist=[]
        for t in ticks:
            u=h.copy()
            u[:,5:]=np.roll(h[:,5:],1,axis=0);u[:,0]=x[t]
            z=(mat[:,0]@u[...,None])[...,0]
            sign=np.where(z[:,0]<0,-1,1);z[:,0]*=sign
            h=(mat[:,1]@z[...,None])[...,0]
            close(a*h[:,0]+bias,p[t])
            hist.append(np.column_stack([u,z,h,sign]))
        close(tape[b,:,:,:28],np.stack(hist[:-1],axis=1))
        dy=np.zeros_like(h)
        for r in reversed(range(64)):
            t=ticks[r]
            if r<63:close(dy[:,5:],tape[b,:,r,28:])
            dy[:,0]=a*(x[t+1]-p[t])
            for j in range(n):
                m=dy[j]@mat[j,1];m[0]*=hist[r][j,27];dy[j]=m@mat[j,0]
            dy[:,5:]=np.roll(dy[:,5:],-1,axis=0)
        def impact(j,g):
            f=tape[b,j,:len(g)]
            out=np.pad(g,((0,0),(5,0)))
            mid=out@mat[j,1];mid[:,0]*=f[:,27]
            l=sum(np.linalg.norm(x)**2 for x in (out.T@f[:,9:18],mid.T@f[:,:9]))
            return l,(mid@mat[j,0])[:,5:]
        for j in [0,1,n-1,n//2]:
            f=tape[b,j];u=f[:,:9];m=f[:,23:27];g=f[:,28:]
            for h,design in enumerate([None,np.c_[u,u*f[:,27:28]],np.c_[u,u*np.sign(u@s['plane'][j])[:,None]],u,
                        np.c_[m,np.array([np.outer(v,v)[np.triu_indices(4)] for v in m]),m**3]]):
                err=g if design is None else g-design@np.linalg.lstsq(design,g,rcond=1e-10)[0]
                l,back=impact(j,err)
                q,_=impact(j-1,back[1:])
                close([np.sum(err**2),l,q],s['diag'][h,b,j])
def intervals():
    summary=json.loads((BASE/'summary.json').read_text())
    rng=np.random.default_rng(914)
    sample=rng.choice(12,size=(20000,12))
    for j,n in enumerate((16,48,80)):
        a=[]
        for k in range(12):
            s=load(3*k+j);r=[s['loss'][:,h-32:h,::16].sum((1,2))/((n//16)*2047) for h in [768,1600,2432]]
            a.append(np.mean(r,axis=0))
        a=np.array(a)
        q=summary[str(n)]['windows']['Far late']['loss']
        close(q['mean'],a.mean(0))
        for m in range(10):
            d=a[:,m]-a[:,0];lo,hi=np.percentile(d[sample].mean(1),[2.5,97.5])
            e=q['diff'][m];close([lo,hi,d.mean()],[e['lo'],e['hi'],e['mean']])

if __name__=='__main__':
    for i in (0,2):
        replay(i);print('Verified projections and Global',i,flush=True)
    intervals()
    print('Primary intervals matched')
