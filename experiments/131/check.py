from precheck import *
import json
def job(i):
    a=load(i);n=cfg(i)[1];t=cut(i);times=a['time'];q=a['samples']
    assert q.shape==(60,8,n,15) and all(np.isfinite(v).all() for v in a.values())
    assert a['score'].shape==(t[-1]//512,8,5,4)
    eq(q[:,:,:,:4],np.broadcast_to(q[:,:1,:,:4],q[:,:,:,:4].shape))
    eq(q[:,:,:,11:],np.broadcast_to(q[:,:1,:,11:],q[:,:,:,11:].shape))
    eq(q[:,1,:,1],q[:,1,:,4]);eq(q[:,:,::2,3]+q[:,:,1::2,3],1.)
    eq(q[2::5,:,:,0],np.where(q[1::5,:,:,3],q[1::5,:,:,2],q[1::5,:,:,1]))
    op=q[:,:,:,7:11].reshape(60,8,-1,4,4)
    v=(op@q[:,:,:,0].reshape(60,8,-1,4,1)).reshape(60,8,n)/2
    eq(v,q[:,:,:,6]);eq(q[:,:,:,4],np.clip(q[:,:,:,1]+q[:,:,:,5]*v,-1,1))
    assert np.all((q[:,:,:,5]>=0)&(q[:,:,:,5]<=4))
    s=n//4;B=rng(i,802);G=rng(i,800)
    perm=np.arange(s);blind=perm.copy()
    for j,orders in enumerate(a['orders']):
        v=np.searchsorted(t[1:],j*16384,side='right')
        oracle=layout(i,v-6) if v in (6,7) else np.arange(s)
        eq(orders,np.stack([perm,np.arange(s),rng(i,801).permutation(s),blind,oracle]))
        if j>=len(a['cost']):continue
        fresh=(2*G.permutation(s//2)[:,None]+np.arange(2)).reshape(-1,4);eq(fresh,a['quad'][j])
        rank=a['cost'][j].argmax(1);alt=B.integers(1,3,len(rank))
        for h,f in enumerate(fresh):
            if rank[h]:
                for z,k in [(perm,rank[h]),(blind,alt[h])]:
                    z[f[1]],z[f[k+1]]=z[f[k+1]],z[f[1]]
    eq(a['groups'],np.array([np.argsort(layout(i,l))//4 for l in range(2)]))
    eq(a['score'][:,:,:,3].sum(2),n*512)
    for j,(x,coin,g) in enumerate(experience(i)):
        ix=slice(5*j,5*j+5);eq(x[times[ix]-t[j]],q[ix,0,:,2])
        eq(g,a['regions'][j]);eq(g[::2],g[1::2])
        counts=np.bincount(g,minlength=5)*512
        eq(a['score'][t[j]//512:t[j+1]//512,:,:,3],np.broadcast_to(counts,((t[j+1]-t[j])//512,8,5)))
    # Direct summation over disjoint segments.
    d={}
    for name,js,group,num in [('Lead end Late',[2],3,128),('Turn end Late',[5],3,128),
      ('Split end Late',[6],3,128),('Regroup end Late',[7],3,128),('Pooled Late',[6,7],3,128),('Pooled Early',[6,7],1,128),('Risk end Response',[11],1,16),
      ('Switch end Far',[4],4,16),('Returning Ink',[3,8,10],2,4),('Returning Bits',[3,8,10],[0,1],4)]:
        e=sum(a['score'][b,:,h] for j in js for b in range(t[j+1]//512-num,t[j+1]//512) for h in np.atleast_1d(group))
        d[name]=(e[:,:3]/e[:,3:])*[1,2,1]
    loc=json.load(open(BASE/'locations.json'))[str(n)]['values'][i//3]
    for u in range(4):
        group=np.argsort(layout(i,u//2))//4;start=t[6+u//2]+65536*(u%2)
        for k in range(5):
            e=[]
            for step in range(start,start+65536,512):
                slots=a['orders'][step//16384,k]
                e.extend([group[p]==group[h] for p,h in slots.reshape(-1,2)])
            eq(np.mean(e),loc[u][k])
    return d
def check():
    z=json.load(open(BASE/'summary.json'))
    ids=np.random.default_rng(934).choice(12,(20000,12))
    for s,n in enumerate(WIDTHS+['growth']):
        if s<3:
            r=[job(i) for i in range(s,36,3)]
            if s==0:small=r
        else:r=[{k:v-b[k] for k,v in a.items()} for a,b in zip(r,small)]
        for w in r[0]:
            p=np.array([a[w] for a in r])
            for k,key in enumerate(['prior','hidden','update','saving','unseen','change']):
                u=(p if k<3 else p-p[:,:1])[:,:,k%3]
                vals=z[str(n)][w][key]
                eq(np.array([v['values'] for v in vals]),u.T)
                eq([v['mean'] for v in vals],u.mean(0))
                eq([[v['lo'],v['hi']] for v in vals],np.quantile(u[ids].mean(1),[.025,.975],axis=0).T)
                eq([v['wins'] for v in vals],(u>0).sum(0))
        print(n,'checked examples, exposures, scores and intervals',flush=True)
if __name__=='__main__':check()
