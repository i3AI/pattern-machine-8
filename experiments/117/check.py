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
def allpairs(X,V,m,empty):
    n=V.shape[1];stack=[]
    for sl in layers(n):
        z=X.reshape(len(V),X.shape[1],-1,2);stack.append(z)
        a=V[:,None,sl,3];phi=V[:,None,sl,5]
        u=z[:,:,:,0]*np.cos(a)+z[:,:,:,1]*np.sin(a)
        co=np.cos(phi);si=np.sin(phi)
        if empty:
            X=u/np.sqrt(2) if m==6 and not sl.start else co*u
        elif m==6 and not sl.start:
            X=(u+np.concatenate((V[:,None,sl,6],u[:,:-1]),axis=1))/np.sqrt(2)
        elif (co==1).all() and (si==0).all():X=u
        else:
            co=co[:,0];si=si[:,0];h=V[:,sl,6]
            Z=np.empty((X.shape[1],len(V),u.shape[-1]))
            for t,U in enumerate(u.transpose(1,0,2)):
                Z[t]=co*U+si*h;h=si*U-co*h
            X=Z.transpose(1,0,2)
    return np.concatenate([*stack,X[:,:,None,:],X[:,:,None,:]],axis=2)
def replaywindow(x,maps,first,m):
    n=x.shape[1];J=first//512;V=maps[J:J+16]
    X=x[first:first+8192].reshape(16,512,n)
    A=basis(V[:,:-2,4])
    Y=x[first+1:first+8193].reshape(16,512,n)@A.transpose(0,2,1)
    I=allpairs(X,V,m,False);E=allpairs(X,V,m,True)
    W=V[:,:,:3].copy();p=np.empty_like(X);q=p.copy();e=p.copy()
    for t in range(0,512,B):
        l=slice(t,t+B);r=I[:,l]
        out=lambda U:np.einsum('btnj,bnj->btn',U,W[:,:,:2])+W[:,None,:,2]
        p[:,l]=out(r);q[:,l]=p[:,l];e[:,l]=out(E[:,l])
        q[:,l,-2]-=r[:,:,-1,1]*W[:,None,-2,1]
        q[:,l,-1]-=r[:,:,-1,0]*W[:,None,-1,0]
        dy=Y[:,l]-p[:,l]
        G=np.empty_like(W)
        G[:,:,:2]=np.einsum('btn,btnj->bnj',dy,r)/B
        G[:,:,2]=dy.mean(1)
        W+=.12*np.clip(G,-1,1)
    close(W,maps[J+1:J+17,:,:3])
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
            if m==7:close(maps[:-1,:,5],timing[::16])
            else:close(maps[0],initial(i,w,m))
            if m!=6:close(a['energy'][m,:,0],a['energy'][m,:,1]+maps[-1,:,6]**2)
            state=a['samplemaps'][m]
            T=times//32*32
            X=x[T[:,None]+np.arange(32)]
            A=basis(state[:,:-2,4])
            for tag,erase in [('examples',False),('eraseexamples',True)]:
                I=allpairs(X,state,m,erase)[np.arange(len(T)),times%32]
                F=(I*state[:,:,:2]).sum(2)+state[:,:,2]
                close(np.einsum('bn,bnj->bj',F,A),a[tag][m])
                if not erase:
                    F[:,-2]-=I[:,-2,1]*state[:,-2,1]
                    F[:,-1]-=I[:,-1,0]*state[:,-1,0]
                    close(np.einsum('bn,bnj->bj',F,A),a['cutexamples'][m])
        else:
            y=rawflat(x,m==8)
            close(y[times],a['examples'][m],1.e-8)
            close((((y-x[1:])**2).sum(1)*mask).reshape(-1,B).sum(1),a['loss'][m],1.e-8)
        visits=[]
        for j in (0,2):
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
        for j,name in enumerate(['A late','B late']):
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
