from precheck import *
import json
def job(i):
    a=load(i);n=cfg(i)[1];t=cut(i);times=a['time'];q=a['samples']
    assert q.shape==(70,8,n,11) and all(np.isfinite(v).all() for v in a.values())
    assert a['score'].shape==(t[-1]//512,8,8,4)
    eq(q[:,:,:,:4],np.broadcast_to(q[:,:1,:,:4],q[:,:,:,:4].shape))
    eq(q[:,1,:,1],q[:,1,:,4]);eq(q[:,:,::2,3]+q[:,:,1::2,3],1.)
    eq(q[2::5,:,:,0],np.where(q[1::5,:,:,3],q[1::5,:,:,2],q[1::5,:,:,1]))
    op=q[:,:,:,7:11].reshape(70,8,-1,4,4)
    v=(op@q[:,:,:,0].reshape(70,8,-1,4,1)).reshape(70,8,n)/2
    eq(v,q[:,:,:,6]);eq(q[:,:,:,4],np.clip(q[:,:,:,1]+q[:,:,:,5]*v,-1,1))
    assert np.all((q[:,:,:,5]>=0)&(q[:,:,:,5]<=4))
    s=n//4
    marks=a['marks'];assert marks.shape==(t[-1],s) and set(np.unique(marks))<={0,1,2}
    for k in range(s):
        ix=np.flatnonzero(marks[:,k])
        gaps=np.diff(np.r_[-1,ix]);assert gaps.min()>=8 and gaps.max()<=128
        assert (gaps[marks[ix,k]==2]==128).all() and t[-1]-1-ix[-1]<128
    val=json.load(open(BASE/'clocks.json'))[str(n)]['values'][i//3]
    for j,(l,h) in enumerate([(t[13]-65536,t[13]),(t[14]-65536,t[14]),(0,t[-1])]):
        r=val[j];y=marks[l:h]
        eq([np.count_nonzero(y),np.count_nonzero(y==2)],r[:2])
        eq(r[2],r[1]/r[0])
        eq(r[7],np.count_nonzero(marks[:h])//s-np.count_nonzero(marks[:l])//s)
        eq(r[8],np.count_nonzero(marks[:h-512])//s-np.count_nonzero(marks[:max(l-512,0)])//s)
        eq(r[11:],a['lost'][l//512:h//512].sum(0))
        if j<2:
            ix=np.repeat(long(i,j),2)
            rate=np.count_nonzero(y,axis=0)*1000/(h-l)
            eq([rate.mean(),rate[~ix].mean(),rate[ix].mean(),rate[ix].mean()-rate[~ix].mean()],r[3:7])
    eq(a['score'][:,:,:,3].sum(2),n*512)
    for j,(x,coin,g) in enumerate(experience(i)):
        ix=slice(5*j,5*j+5);eq(x[times[ix]-t[j]],q[ix,0,:,2])
        eq(g,a['regions'][j]);eq(g[::2],g[1::2])
        counts=np.bincount(g,minlength=8)*512
        eq(a['score'][t[j]//512:t[j+1]//512,:,:,3],np.broadcast_to(counts,((t[j+1]-t[j])//512,8,8)))
    d={}
    for name,js,group,num in [('Lead end Late',[2],3,128),('Turn end Late',[5],3,128),
      ('Split end Late',[6],3,128),('Regroup end Late',[7],3,128),
      ('Pace end Late',[12],[3,7],128),('Reverse end Late',[13],[3,7],128),
      ('Pooled Late',[12,13],[3,7],128),('Pooled Short',[12,13],3,128),('Pooled Long',[12,13],7,128),
      ('Pooled Early',[12,13],[1,5],128),('Risk end Response',[11],1,16),
      ('Switch end Far',[4],4,16),('Returning Ink',[3,8,10],2,4),('Returning Bits',[3,8,10],[0,1],4)]:
        e=sum(a['score'][b,:,h] for j in js for b in range(t[j+1]//512-num,t[j+1]//512) for h in np.atleast_1d(group))
        d[name]=(e[:,:3]/e[:,3:])*[1,2,1]
    return d
def check():
    z=json.load(open(BASE/'summary.json'))
    ids=np.random.default_rng(936).choice(12,(20000,12))
    for s,n in enumerate(WIDTHS+['growth']):
        if s<3:
            r=[job(i) for i in range(s,36,3)]
            if s==0:small=r
        else:r=[{k:v-b[k] for k,v in a.items()} for a,b in zip(r,small)]
        for w in r[0]:
            p=np.array([a[w] for a in r])
            for k,key in enumerate(['prior','hidden','energy','saving','unseen','difference']):
                u=(p if k<3 else p-p[:,:1])[:,:,k%3]
                vals=z[str(n)][w][key]
                eq(np.array([v['values'] for v in vals]),u.T)
                eq([v['mean'] for v in vals],u.mean(0))
                eq([[v['lo'],v['hi']] for v in vals],np.quantile(u[ids].mean(1),[.025,.975],axis=0).T)
                eq([v['wins'] for v in vals],(u>0).sum(0))
        print(n,'checked examples, exposures, scores and intervals',flush=True)
if __name__=='__main__':check()
