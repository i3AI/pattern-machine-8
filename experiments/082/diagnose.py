from score import *
def trace(s,n):
    r=read(s,n)
    p=play(r)[0];x=r['x'];m=masks(r)['Arrival']
    _,(idx,valid,own,*_)=evidence(x)
    h=normal(own)
    result={}
    for d in range(2):
        t,i=np.nonzero(m[:,d])
        j=t//8
        ok=(j>=2)&valid[j,1]&(((j-1)//8)==((j-3)//8))
        t=t[ok];i=i[ok];j=j[ok];l=d*n+i
        a=r['contacts'][j//16,0,l]
        w=r['slow'][0,j,l]
        q=w[:,:1]*h[j,l]+w[:,1:]*h[j-2,a]
        q=np.where((w==0).all(1,keepdims=True),h[j,l],q)
        choice=np.where(valid[j],q,-np.inf).argmax(1)
        weights=r['bank'][idx[j,choice],l]
        past=(weights*x[t[:,None],d,(i[:,None]+np.arange(-1,2))%n]).sum(1)
        cost=(np.stack([p[0,t,d,i],past,p[8,t,d,i],p[9,t,d,i]])-x[t+1,d,i])**2
        g=world(r)[0][:-1].reshape(T-1,2*n)
        same=g[t,a]==g[t,l]
        leader=r['lag'].ravel()[a]==0
        tab={}
        for k,b in [('Leader',same&leader),('Follower',same&~leader),('Other',~same)]:
            tab[k]=dict(count=int(b.sum()),loss=cost[:,b].mean(1).tolist() if b.any() else None)
        result[key(n,d)]=tab
    (BASE/'timing'/file(s,n).name).write_text(json.dumps(result,allow_nan=False))
def merge():
    result={}
    for n,d in CASES:
        k=key(n,d)
        v=[json.loads((BASE/'timing'/file(s,n).name).read_text())[k] for s in SEEDS]
        result[k]={}
        for label in v[0]:
            counts=[b[label]['count'] for b in v]
            tab=dict(count=counts)
            if min(counts)>0:
                a=np.array([b[label]['loss'] for b in v])
                tab.update(raw=a.tolist(),means=a.mean(0).tolist(),stats=[stat(j-a[:,0]) for j in a.T[1:]])
                print(k,label,sum(counts),np.round(np.array(tab['stats'])[:,:3],4))
            else:print(k,label,counts)
            result[k][label]=tab
    (BASE/'diagnosis.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)>1:trace(*job(int(sys.argv[1])))
    else:merge()
