from run import *
DRAWS=np.random.default_rng(890).integers(12,size=(20000,12))
def stat(x):
    if not np.isfinite(x).all():return None
    return [x.mean(),*np.percentile(x[DRAWS].mean(1),[2.5,97.5]),int(sum(x>0)),np.median(x),x.min(),int(SEEDS[x.argmin()])]
def masks(r):
    a=r['mode'];diff=a!=a[:,:1]
    change=np.zeros_like(diff);change[:,1:]=a[:,1:]!=a[:,:-1]
    back=change&(np.cumsum(change,axis=1)>1)
    age=np.zeros_like(a,dtype=int)
    for b in range(1,B):age[:,b]=np.where(change[:,b],0,1+age[:,b-1])
    new=np.zeros_like(diff)
    for i,x in enumerate(a):
        seen=set();local=[set() for s in x[0]]
        for b,row in enumerate(x):
            new[i,b]=tuple(row) not in seen and all(y in l for y,l in zip(row,local))
            seen.add(tuple(row))
            for y,l in zip(row,local):l.add(y)
    full=np.ones_like(diff)
    return dict(Life=full,First=full&(np.arange(B)[:,None]<32),Late=full&(np.arange(B)[:,None]>=384),
                Return=back,Following=(age>0)&(age<=3)&(np.cumsum(change,axis=1)>1),Lag=back&(r['lag'][:,None,:]==1),
                Stable=age>=4,Private=r['shock'],Novel=new)
def scores(i):
    n,link=job(i);r=world(i);z=read(i)
    f=z['prediction'].transpose(1,0,3,2,4,5).astype(float)
    loss=(f-r['y'][:,:,:,None,:,6:])**2
    hidden=np.take_along_axis(loss,1-r['label'][:,:,:,None,:,None],-1)[...,0].mean(-1)
    choice=z['choice'].transpose(1,0,3,2,4)
    prev=np.roll(choice,1,axis=-1);prev[:,1:,:,:,0]=choice[:,:-1,:,:,-1];prev[:,0,:,:,0]=choice[:,0,:,:,0]
    w=z['write'];past=np.roll(w,1,axis=0);past[0]=0
    metrics=dict(Hidden=hidden,Full=loss.mean((-1,-2)),Switch=(choice!=prev).mean(-1),
            Override=(w!=(z['d']>0)).transpose(1,0,3,2),ReadChange=(z['read']!=past).transpose(1,0,3,2),
            WriteChange=(w!=past).transpose(1,0,3,2))
    ans={}
    for j,lab in enumerate(['Text','Ink']):
        parts={}
        for name,mask in masks(r).items():
            active=mask&(np.arange(n)%2==j)
            count=active.sum((1,2))
            block=dict(count=count.tolist())
            for key,values in metrics.items():
                rows=(values*active[...,None]).sum((1,2))/np.maximum(count[:,None],1)
                block[key]=[v.tolist() if k else None for k,v in zip(count,rows)]
            parts[name]=block
        ans[lab+str(n)]=parts
    return ans
def summarize(raw):
    z={}
    for key,v in raw.items():
        z[key]={}
        for w in v[0]:
            cells=[a[w] for a in v];out={'count':[a['count'] for a in cells]}
            for field in cells[0]:
                if field=='count':continue
                if any(None in a[field] for a in cells):continue
                rows=np.array([a[field] for a in cells])
                out[field]={'means':rows.mean(1).tolist()}
                if field in ['Full','Hidden']:
                    pairs=[(j,0,'vs'+m) for j,m in enumerate(NAMES[1:],1)]+[(3,1,'ReadSolo'),(7,8,'ToldPool'),(7,2,'LocalPool'),(3,2,'LocalSolo')]
                    for x,y,name in pairs:
                        a,b=rows[:,:,x]-rows[:,:,y]
                        out[field][name]=[stat(u) for u in (a,b,a-b)]
            z[key][w]=out
    return z
if __name__=='__main__':
    raw={}
    for i in range(4):
        for k,v in scores(i).items():raw.setdefault(k,[]).append(v)
    z=summarize(raw)
    for f,data in [('raw',raw),('summary',z)]:
        (BASE/(f+'.json')).write_text(json.dumps(data,allow_nan=False))
    for key,v in z.items():
        print(key, 'Linked',np.round(v['Life']['Hidden']['means'][0],4))
        for name in ['vsRead','vsMatchRead','vsLocal','vsMatchLocal','vsRaw','vsLate','vsShared','vsPool','ReadSolo','ToldPool','LocalPool']:
            print(name,np.round(v['Life']['Hidden'][name][0][:3],5))
        for w,k in [('Life','vsLocal'),('Private','vsLocal'),('Return','vsRead'),('Lag','vsLocal'),('Novel','vsShared')]:
            print(w,*[np.round(d[:3],5) for d in v[w].get('Hidden',{}).get(k,[])])
        print('joint changed write',v['Life']['Override']['means'][0][0])
