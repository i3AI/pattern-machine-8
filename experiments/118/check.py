from precheck import *
import json
def rawflat(x,pair):
    n=x.shape[1];W=np.zeros((n,n+1));out=[]
    mask=np.arange(n)[:,None]//2==np.arange(n)[None,:]//2
    for t in range(0,len(x)-1,B):
        a=np.column_stack((x[t:t+B],np.ones(B)))
        p=a@W.T;out.append(p)
        G=(x[t+1:t+B+1]-p).T@a
        if pair:G[:,:-1]*=mask
        W+=.12*np.clip(G/(B if pair else max(n,B)),-1,1)
    return np.concatenate(out)
def inputs(X,V,m):
    n=V.shape[1];stack=[]
    for sl in layers(n):
        z=X.reshape(len(V),X.shape[1],-1,2);stack.append(z)
        a=V[:,None,sl,3];X=z[:,:,:,0]*np.cos(a)+z[:,:,:,1]*np.sin(a)
    pairs=np.concatenate([*stack,X[:,:,None,:],X[:,:,None,:]],axis=2)
    h=V[:,:,8:10].copy();h[:,-1]=h[:,-2]
    r=V[:,:,7,None].copy();r[:,-1]=r[:,-2];c=np.sqrt(1-r*r)
    older=np.zeros_like(pairs)
    if m!=5:
        for j in range(pairs.shape[1]):
            older[:,j]=h
            h=r*h+c*pairs[:,j]
    return np.concatenate([pairs,older],axis=-1)
def predict(I,W):
    now=np.einsum('btnj,bnj->btn',I[:,:,:,:2],W[:,:,:2])+W[:,None,:,2]
    p=now+np.einsum('btnj,bnj->btn',I[:,:,:,2:],W[:,:,5:7])
    q=p.copy()
    for b in (0,1):
        i=-2+b
        q[:,:,i]-=I[:,:,i,1-b]*W[:,None,i,1-b]+I[:,:,i,3-b]*W[:,None,i,6-b]
    return p,q,now
def replaywindow(x,maps,first,m):
    n=x.shape[1];J=first//512;V=maps[J:J+16]
    X=x[first:first+8192].reshape(16,512,n)
    A=basis(V[:,:-2,4])
    Y=x[first+1:first+8193].reshape(16,512,n)@A.transpose(0,2,1)
    I=inputs(X,V,m)
    W=V.copy();p=np.empty_like(X);q=p.copy();e=p.copy()
    for t in range(0,512,B):
        l=slice(t,t+B);r=I[:,l]
        p[:,l],q[:,l],e[:,l]=predict(r,W)
        dy=Y[:,l]-p[:,l]
        G=np.einsum('btn,btnj->bnj',dy,r)/B
        W[:,:,[0,1,5,6]]+=.12*np.clip(G,-1,1)
        W[:,:,2]+=.12*np.clip(dy.mean(1),-1,1)
    close(W[:,:,[0,1,2,5,6]],maps[J+1:J+17,:,[0,1,2,5,6]])
    return [(z@A).reshape(-1,n) for z in (p,q,e)]
def verify(i):
    x,w,timing=world(i);n=len(w);c=cut(i);a=load(i);worldcheck(i,x)
    assert np.isfinite(x).all() and a['identity'].max()<1.e-11
    times=a['time'];Q=frames(i)[1]
    mask=np.ones(c[-1]);mask[c[1:]-1]=0
    rows=[]
    for m in range(10):
        if m<8:
            maps=a['maps'][m]
            close(maps[0],initial(i,w,m))
            assert abs(maps[:,:,7]).max()<=.95
            state=a['samplemaps'][m]
            T=times//32*32
            X=x[T[:,None]+np.arange(32)]
            A=basis(state[:,:-2,4])
            for tag,F in zip(('examples','cutexamples','eraseexamples'),predict(inputs(X,state,m),state)):
                close(np.einsum('bn,bnj->bj',F[np.arange(len(T)),times%32],A),a[tag][m],1e-8)
        else:
            y=rawflat(x,m==8)
            close(y[times],a['examples'][m],1.e-8)
            close((((y-x[1:])**2).sum(1)*mask).reshape(-1,B).sum(1),a['loss'][m],1.e-8)
        visits=[]
        for j in (0,2,8,9):
            first=c[j+1]-8192
            predictions=replaywindow(x,maps,first,m) if m<8 else [y[first:first+8192]]
            scores=[]
            for key,out in zip(['','cut','erase'],predictions):
                diff=out[:-1]-x[first+1:first+8192]
                sl=slice(first//B,(first+8192)//B)
                score=((diff@Q.T)**2).mean(0)
                close(score,a[key+'axes'][m,sl].sum(0)/8191)
                close((diff*diff).mean(),a[key+'loss'][m,sl].sum()/(8191*n))
                d=delayed(i,j)
                scores.append([score[d],score[1-d],score.mean()])
            if m>=8:scores+=[[0]*3]*2
            visits.append(scores)
        rows.append(visits)
    return rows
def main():
    idx=np.random.default_rng(924).choice(12,(20000,12))
    groups=[]
    for j in range(3):
        groups.append(np.array([verify(i) for i in range(j,36,3)]))
        print('Checked',cfg(j)[1],flush=True)
    z=json.loads((BASE/'summary.json').read_text())
    for n,a in zip(['8','32','128','growth'],groups+[groups[-1]-groups[0]]):
        for j,name in enumerate(['A late','B late','Window late','Flip late']):
            for m in range(10):
                v=a[:,m,j,0];keys={}
                for h,label in enumerate(['fast','slow','top']):
                    keys[label]=v[:,h]
                    keys['diff '+label]=v[:,h]-a[:,0,j,0,h]
                    if m<8:
                        keys['cut '+label]=a[:,m,j,1,h]-v[:,h]
                        keys['erase '+label]=a[:,m,j,2,h]-v[:,h]
                if m<8:keys['selective']=keys['erase slow']-keys['erase fast']
                for key,b in keys.items():
                    r=z[n][name][key][m]
                    close(r['values'],b)
                    close([r['mean'],r['lo'],r['hi']],[b.mean(),*np.percentile(b[idx].mean(1),[2.5,97.5])])
    print('Primary measurements and intervals matched')
if __name__=='__main__':main()
