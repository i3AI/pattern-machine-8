from precheck import *
import json
def job(i):
    a=load(i);n=cfg(i)[1];t=cut(i);q=a['samples'];s=a['score']
    assert q.shape==(66,7,12,n) and all(np.isfinite(v).all() for v in a.values())
    assert s.shape==(1040,7,9,6)
    eq(s[:,:,:5,3].sum(2),512*n);assert (s[:,:,:,5]>=s[:,:,:,4]).all()
    eq(q[:,:,2],np.broadcast_to(q[:,:1,2],q[:,:,2].shape))
    eq(q[:,:,4],np.clip(q[:,:,1]+q[:,:,5]*q[:,:,6],-1,1))
    eq(q[:,:,3,::2]+q[:,:,3,1::2],1.)
    bids=q[:,:,7];diff=bids[:,:,::2]-bids[:,:,1::2]
    eq(q[:,:,3,::2],a['coins'][:,None,:]<.5+.25*np.sign(diff))
    eq(bids[:,4],0.);eq(bids[:,6],a['wires'])
    eq(bids[:,:4],(q[:,:4,9]+q[:,:4,11])*q[:,:4,8])
    eq(q[:,1,10],q[:,1,11])
    for b in [1,4]:
        eq(q[b+1::6,:,0],np.where(q[b::6,:,3],q[b::6,:,2],q[b::6,:,1]))
    for j in [4,7]:
        z=s[t[j]//512:t[j+1]//512]
        for a1,b in [(1,5),(3,7)]:
            eq(z[:, :,b:b+2,4:].sum(2),z[:,:,a1,4:])
            eq(z[:,:,a1,3].sum(0),131072*n//4)
            eq(z[:,:,a1,5].sum(0),131071*n//4)
            eq(z[1:,:,b:b+2,:4].sum(2),z[1:,:,a1,:4])
    d={}
    for name,js,group,num in [
      ('Lead end Late',[1],3,128),('Common end Late',[4],3,128),('Many end Late',[7],3,128),
      ('Pooled Late',[4,7],3,128),('Pooled New',[4,7],7,128),('Pooled Stable',[4,7],8,128),
      ('Pooled Early',[4,7],1,128),('Risk end Response',[10],1,16),
      ('Need end Target',[2],[2,3],16),('Switch end Target',[5],[2,3,4],16),('Return end Target',[8],[2,3],16),
      ('Switch end Far',[5],4,16),('Returning Ink',[3,6,9],2,4),('Returning Bits',[3,6,9],[0,1],4)]:
        e=sum(s[b,:,h] for j in js for b in range(t[j+1]//512-num,t[j+1]//512) for h in np.atleast_1d(group))
        p=(e[:,:3]/e[:,3:4])*[1,2,1]
        v=e[:,4]/np.maximum(e[:,5],1)
        d[name]=np.column_stack((p,p-p[0],v,v[0]-v,p[:,2]-p[:,0]))
    return d
def check():
    z=json.load(open(BASE/'summary.json'))
    ids=np.random.default_rng(935).choice(12,(20000,12))
    for s,n in enumerate(WIDTHS+['growth']):
        if s<3:
            r=[job(i) for i in range(s,36,3)]
            if s==0:small=r
        else:r=[{k:v-b[k] for k,v in a.items()} for a,b in zip(r,small)]
        for w in r[0]:
            p=np.array([a[w] for a in r])
            for k,key in enumerate(['prior','hidden','fast','saving','unseen','difference','access','adv','correction']):
                u=p[:,:,k]
                vals=z[str(n)][w][key]
                eq(np.array([v['values'] for v in vals]),u.T)
                eq([v['mean'] for v in vals],u.mean(0))
                eq([[v['lo'],v['hi']] for v in vals],np.quantile(u[ids].mean(1),[.025,.975],axis=0).T)
                eq([v['wins'] for v in vals],(u>0).sum(0))
        print(n,'checked examples, exposures, scores and intervals',flush=True)
if __name__=='__main__':check()
