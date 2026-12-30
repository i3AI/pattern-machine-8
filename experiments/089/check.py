from score import *
def same(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-9)
idx=np.random.default_rng(889).choice(12,(20000,12))
def interval(x):
    return [np.mean(x),*np.quantile(x[idx].mean(axis=1),[.025,.975]),int(sum(x>0)),np.median(x),np.min(x),int(np.argmin(x))]
raw=json.loads((BASE/'raw.json').read_text())
summary=json.loads((BASE/'summary.json').read_text())
diag={};samples=[]
for i in [0,1,4,5]:
    l,d,_=job(i);y,s=stream(l,d,False)
    r=read(i);tag=np.load(BASE/f'tagged{i}.npy')
    for domain in [0,1]:
        name=('Text','Ink')[domain]+str(l)
        iso=read(i-d+2+domain)['forecast'][:,:,0]
        v=raw[name][d]
        b=l*(d!=domain)
        t=np.r_[b:b+l-1,b+2*l:b+3*l-1];u=np.arange(len(t));z=u%(l-1)
        valid={'Both':u>=0,'First':u<l-1,'Return':u>=l-1,'Early':(u>=l-1)&(z<128),'End':u>=len(t)-512}
        assert valid['Early'].sum()==128 and valid['End'].sum()==512
        book=diag.setdefault(name,{w:[] for w in valid})
        for k in range(12):
            pred=r['forecast'][k].astype(float);choice=r['choice'][k].astype(int)
            target=y[k,t+1];hidden=s[k,t+1,1];p=pred[t]
            prev=pred[t-1,0].copy();prev[t==0]=0
            edits=[]
            for j in range(2,8):
                port=s[k,t,j];gain=r['gain'][k,t,port]
                alt=np.clip(p[:,7]+gain*(y[k,t,port]-prev[u,port])[:,None],-1,1)
                edits.append((alt-target)**2)
            err=np.stack(edits,1)
            top=err.sum(-1).argmin(1)
            errs=np.concatenate([(p-target[:,None])**2,err.sum(1)[:,None]/6,err[u,top,None],
                  (iso[k,u+(u>=l-1),None]-target[:,None])**2],1)
            chosen=choice[t+1][:,[0,1,2,3,4,1,0,0]]
            unseen=(np.arange(8)!=chosen[:,:,None])&(np.arange(8)!=s[k,t+1,None,0,None])
            assert (unseen.sum(2)==6).all()
            rows=dict(Hidden=errs[u,:,hidden],Full=errs.sum(2)/8,Unseen=(errs[:,:8]*unseen).sum(2)/6,
                      Frequency=(choice[t,:,None]==np.arange(8)),Switch=(choice[t]!=choice[t-1])&(t[:,None]>0))
            dif=(target[u,hidden]-tag[k,t,hidden])**2
            for w,mask in valid.items():
                for field,val in rows.items():same(val[mask].mean(0),v[w][field][k])
                book[w].append(dif[mask].mean())
            for visit in range(2):
                h=valid[['First','Return'][visit]]
                delta=rows['Hidden'][h,7]-rows['Hidden'][h,0]
                for e,num in enumerate([0,63,127,l//2,delta.argmin(),delta.argmax()]):
                    a=int(t[h][num]);c=int(s[k,a+1,1])
                    sample=dict(i=i,k=k,src=domain,visit=visit,ex=e,t=a,hidden=c,ref=int(s[k,a,0]),ban=int(s[k,a,1]),
                        order=s[k,a,2:8],forced=int(s[k,a,8]),y=y[k,a],target=y[k,a+1],f=pred[a],prev=pred[a-1,0] if a else np.zeros(8),
                        choice=choice[a],bid=r['bid'][k,a],gain=r['gain'][k,a,:,c],hist=y[k,max(0,a-3):a],
                        refs=s[k,max(0,a-3):a,0],past=choice[max(0,a-3):a])
                    samples.append({key:(val.tolist() if isinstance(val,np.ndarray) else val) for key,val in sample.items()})
    print('checked windows',i,flush=True)
for name,orders in raw.items():
    for w,h in summary[name].items():
        for field,vals in h.items():
            a=np.array([v[w][field] for v in orders])
            same(a.mean(1),vals['by_order']);p=a.sum(0)/2;same(p.mean(0),vals['means'])
            for key,v in vals.items():
                if key in ['means','by_order']:continue
                x=100*(p[:,0]/p[:,-1]-1) if key=='Cost' else p[:,POOL.index(key)]-p[:,0]
                same(interval(x),v)
        p=np.array([v[w]['Hidden'] for v in orders]).mean(0)
        tagged=np.array(diag[name][w]).reshape(2,12).mean(0)
        diag[name][w]=dict(raw=diag[name][w],tagged=tagged.mean(),saved=interval(p[:,6]-tagged),
                            cost=interval(100*(p[:,6]/tagged-1)))
        if w in ['Return','Early','End']:
            print(name,w,'saved',np.round(diag[name][w]['saved'][:3],5),'cost',np.round(diag[name][w]['cost'][:3],2))
assert len(samples)==1152
for f,a in [('diagnosis',diag),('examples',samples)]:
    (BASE/(f+'.json')).write_text(json.dumps(a,allow_nan=False,separators=(',',':')))
scale={}
for src in ['Ink','Text']:
    def vals(length,window):
        return np.mean([v[window]['Hidden'] for v in raw[src+str(length)]],0)
    pooled=[vals(n,'Both') for n in [2048,8192]]
    rt=[vals(n,'Return') for n in [2048,8192]]
    change=pooled[1]-pooled[0]
    scale[src]=dict(error=interval(change[:,0]),overUniform=interval(change[:,8]-change[:,0]),
        overRandom=interval(change[:,1]-change[:,0]),cost=interval(100*(rt[1][:,0]/rt[1][:,-1]-rt[0][:,0]/rt[0][:,-1])))
    print(src,{k:np.round(v[:3],5).tolist() for k,v in scale[src].items()})
(BASE/'scale.json').write_text(json.dumps(scale,allow_nan=False))
