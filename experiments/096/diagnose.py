from score import *
def swap(i):
    k,o,w=config(i)
    inp=world(k,o);x,_,lag,_=inp
    loss,_,ef,ex,full=compute(k,w,0,inp,True)
    z=load(i)
    assert np.array_equal(loss.astype('f'),z['loss'][0])
    # Replay the live inputs through the saved maps. Then branch at 12 and 13.
    n=w+1
    mat=full[:,:,0,:-2].reshape(NB,16,2,n,n)
    a=full[:,:,0,-2];b=full[:,:,0,-1]
    buf=np.zeros((T,16,n))
    for t in range(T):
        v=buf[t]
        v[:,0]=x[t]
        if t:
            v[1:,1:]=buf[t-1,:-1,1:]
            v[0,1:]=buf[t-1,-1,1:]
        v[:]=np.einsum('nij,nj->ni',mat[t//64,np.arange(16),(x[t]>=0).astype(int)],v)
    times=np.where((lag>0)&(np.arange(T)%64>=8))[0]
    rows=times//B
    y=x[times+1,0]
    source1=x[times-8,8];source2=x[times-7,9]
    changed=source1!=source2
    other=y*source1*source2
    live=ex[times,0,0]
    pred=[]
    for arm in [-1,12,13,-2]:
        v=buf[times-5,11,1:]
        for j in range(12,17):
            obs=x[times-16+j,j%16]
            if arm==-2 and j==12:obs=-obs
            pick=(obs>=0)^(j==arm)
            q=mat[rows,j%16,pick.astype(int)]
            u=np.column_stack([obs,v])
            result=np.einsum('nij,nj->ni',q,u)
            v=result[:,1:]
        pred.append(result[:,0]*a[rows,0]+b[rows,0])
    pred=np.stack(pred)
    np.testing.assert_allclose(pred[0],live,atol=1e-8,rtol=0)
    record=np.stack([(pred-y)**2,(pred-other)**2],2)
    pick=np.array([np.where((times>=v*12288)&(times<(v*12288+8192))&changed)[0][[0,1024,-1]] for v in range(3)]).ravel()
    traces=dict(t=times[pick].tolist(),x8=source1[pick].tolist(),x9=source2[pick].tolist(),cue=x[times[pick]-4,12].tolist(),lag=lag[times[pick]].tolist(),y=y[pick].tolist(),alt=other[pick].tolist(),p=pred[:,pick].T.tolist())
    return np.stack([record.mean(1),record[:,changed].mean(1)]),int(changed.sum()),traces
if __name__=='__main__':
    out={}
    for w in W:
        pairs=[swap(i) for i in range(48) if config(i)[2]==w]
        m=np.stack([p[0] for p in pairs]).reshape(12,2,2,4,2).mean(1)
        out[str(w)]=dict(raw=m.tolist(),changes=[p[1] for p in pairs],examples=[p[2] for p in pairs])
        for j,window in enumerate(('all','disagree')):
            v=m[:,j]
            rec=dict(mse=v.mean(0).tolist())
            for h,label in enumerate(['swap','next','flip'],1):
                rec[label]=dict(cost=stat(v[:,h,0]-v[:,0,0]),saved=stat(v[:,0,1]-v[:,h,1]),gap=stat(v[:,h,1]-v[:,0,0]))
            out[str(w)][window]=rec
            print(w,window,np.round(v.mean(0),4),flush=True)
    (BASE/'swap.json').write_text(json.dumps(out,indent=2)+'\n')
