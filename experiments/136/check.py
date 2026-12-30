from precheck import *
import json
def job(i):
    a=load(i);n=cfg(i)[1];t=cut(i);q=a['samples'];s=a['score']
    assert q.shape==(78,9,n,12) and all(np.isfinite(v).all() for v in a.values())
    assert s.shape==(2568,9,9,7)
    assert a['frames'].shape==(20,3,192)
    eq(np.linalg.norm(a['frames'][:,:,:128].reshape(20,3,2,64),axis=-1),1)
    eq(a['frames'][:,2,:64],np.tile(System(i).links[2,0,:64],(20,1)))
    eq(s[:,:,:,4].sum(2),1024*n)
    eq(q[:,:,:,:4],np.broadcast_to(q[:,:1,:,:4],q[:,:,:,:4].shape))
    eq(q[:,:,::2,3]+q[:,:,1::2,3],1.)
    eq(q[:,:,:,4],np.clip(q[:,:,:,1]+q[:,:,:,5]*q[:,:,:,6],-1,1))
    eq((q[:,:,:,7:11].reshape(78,9,-1,4,4)@q[:,:,:,0].reshape(78,9,-1,4,1)).reshape(78,9,n)*.5,q[:,:,:,6])
    assert (q[:,:,:,11]>=0).all() and (q[:,:,:,11]<=4).all()
    assert (s[:,:,:,6]<=s[:,:,:,4]).all()
    for b in [1,3]:
        eq(q[b+1::6,:,:,0],np.where(q[b::6,:,:,3],q[b::6,:,:,2],q[b::6,:,:,1]))
    for j in [11,12]:
        ix=slice(t[j]//1024,t[j+1]//1024)
        late,d,polar,H=layout(i,j-11)
        eq(a['H'][j-11],H)
        eq(a['regions'][ix,::4]>=4,np.vstack((np.zeros(n//4,bool),H[1:]!=H[:-1])))
        eq(s[ix,:,3,4]+s[ix,:,7,4],1024*n//4)
        eq(s[ix,:,7,4].sum(0),np.count_nonzero(H[1:,late]!=H[:-1,late])*2048)
    d={}
    for name,js,group,num in [
      ('Link end Late',[11],[3,7],512),('Invert end Late',[12],[3,7],512),('Lead end Late',[1],3,64),
      ('Common end Late',[4],3,64),('Many end Late',[7],3,64),('Pooled Early',[11,12],[1,5],512),
      ('Pooled Late',[11,12],[3,7],512),('Pooled Changed',[11,12],7,512),('Pooled Stable',[11,12],3,512),
      ('Risk end Response',[10],1,8),('Need end Target',[2],[2,3],8),('Switch end Target',[5],[2,3,4],8),
      ('Return end Target',[8],[2,3],8),('Switch end Far',[5],4,8),('Returning Ink',[3,6,9],2,2),
      ('Returning Bits',[3,6,9],[0,1],2)]:
        e=sum(s[b,:,h] for j in js for b in range(t[j+1]//1024-num,t[j+1]//1024) for h in np.atleast_1d(group))
        p=e[:,[0,1,2,3,5,6]]/e[:,4:5]*[1,2,1,1,1,1]
        d[name]=np.column_stack((p,p-p[0]))
    return d
def check():
    z=json.load(open(BASE/'summary.json'))
    ids=np.random.default_rng(939).choice(12,(20000,12))
    for s,n in enumerate(WIDTHS+['growth']):
        if s<3:
            r=[job(i) for i in range(s,36,3)]
            if s==0:small=r
        else:r=[{k:v-b[k] for k,v in a.items()} for a,b in zip(r,small)]
        for w in r[0]:
            p=np.array([a[w] for a in r])
            for k,key in enumerate(['prior','hidden','middle','upper','local','limit','saving','unseen','zmse','qmse','lmse','limitdiff']):
                u=p[:,:,k]
                vals=z[str(n)][w][key]
                eq(np.array([v['values'] for v in vals]),u.T)
                eq([v['mean'] for v in vals],u.mean(0))
                eq([[v['lo'],v['hi']] for v in vals],np.quantile(u[ids].mean(1),[.025,.975],axis=0).T)
                eq([v['wins'] for v in vals],(u>0).sum(0))
        print(n,'checked examples, exposures, scores and intervals',flush=True)
if __name__=='__main__':check()
