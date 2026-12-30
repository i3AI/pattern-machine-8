from score import *
from precheck import prior,close,equal

def verify(i,full=True):
    k,n=cfg(i);g=n//16
    a=load(i);raw,v=world(i);ds,f,var=plan(i,raw)
    t=np.flatnonzero(ds);e=np.arange(16,n+1,16)
    assert len(t)==2048*64-25
    assert a['action'].shape==(5,len(t),g,2)
    assert a['strength'].shape==a['rev'].shape==(5,len(t),g)
    assert all(np.isfinite(b).all() for b in a.values())
    for z in ('snap','listener','source','cue'):
        equal(a[z][:,0],np.repeat(a[z][:1,0],6,axis=0))
    for j,d in [(0,4),(2,8),(4,4)]:
        lo,hi=CUT[j:j+2]*64;sel=np.flatnonzero((t>=lo)&(t<hi))
        rev=a['rev'][:,sel]
        equal(rev[0].sum(0),rev[1].sum(0))
        equal(rev[0].sum(0),rev[2].sum(0))
        equal(np.add.reduceat(rev[0],np.arange(0,len(sel),64)),np.add.reduceat(rev[2],np.arange(0,len(sel),64)))
        for r in range(g):
            visit=np.random.default_rng([130000+k,r,111,j,2])
            block=np.random.default_rng([130000+k,r,111,j,3])
            equal(rev[1,:,r],rev[0,visit.permutation(len(sel)),r])
            for b in range(0,len(sel),64):
                choices=np.arange(b,min(len(sel),b+64))
                equal(rev[2,choices,r],rev[0,block.permutation(choices),r])
        for r in range(g):
            gen=np.random.default_rng([130000+k,r,j])
            gen.choice([-1.,1.],(hi-lo+20,16))
            flips=np.where(gen.random((hi-lo,2))<.1,-1,1)
            equal(f[t[sel],r,6],polarity(i)[r]*flips[t[sel]-lo+d+2,0])
    u=uniforms(i)[t]
    equal(a['rev'][0],u<np.maximum(0,.5-.5*a['strength'][0]))
    equal(a['rev'][3],u<.125)
    equal(a['rev'][4],0)
    live=[];far=[];control=[]
    for m in range(6):
        x=raw.copy()
        if m!=5:
            for j,h in enumerate(e):
                q=a['action'][m,:,j]
                x[t,h-ds[t]+q[:,0]]=q[:,1]
                chosen=np.where(x[t,h-2]>0,x[t,h-ds[t]],x[t,h-ds[t]+1])
                x[t+ds[t]+3,h%n]=chosen*f[t,j,6]
        ori=np.flatnonzero((t>=896*64)&(t<1024*64))
        goal0=f[t[ori],:,0]
        live.append(np.mean(x[t[ori,None]+7,e%n]==goal0))
        if full:
            starts=np.array([512*64,1088*64,1920*64])
            indices=np.r_[POINTS,starts,starts+64]
            p,saved=prior.train(3,x,v,np.zeros((T,n),'u1'),indices)
            close(saved[:6],a['snap'][m],atol=1e-12)
            for j,b in enumerate(starts):
                if m==5:continue
                z=prior.ask(3,saved[[6+j,9+j]],*prior.question(x,np.array([b,b+64]),int(ds[b]),4))
                slopes=z[:,:,[1,4]]
                selected=np.searchsorted(t,[b,b+64])
                close(np.max(abs(slopes),axis=2),a['strength'][m,selected],atol=1e-10)
                equal(np.argmax(abs(slopes),axis=2),a['action'][m,selected,:,0])
                cmd=np.sign(slopes[:,:,0]+0.)
                cmd=np.where(a['action'][m,selected,:,0]==1,np.sign(slopes[:,:,1]),cmd)
                eqsign=np.where(a['rev'][m,selected],-cmd,cmd)*goal0[0]
                if j==1:eqsign*=-1
                equal(eqsign,a['action'][m,selected,:,1])
            err=(p-x[1:])**2;err[CUT[1:]*64-1]=0
            close(groups(err.reshape(NB,64,n).sum(1)),a['loss'][m],atol=1.e-12)
            per=np.zeros((T,g));per[t]=err[t+ds[t]+2,::16]
            close(per.reshape(NB,64,g).sum(1).mean(1),a['targetLoss'][m],atol=1e-11)
            for key,w in [('p',p),('x',x),('y',x[1:])]:equal(w[a['t'][m]][:,[0,6,14]],a[key][m])
            del p,err,x
        hist,ties=common(i,1);q=PROBES
        left,right=hist[q,12::16],hist[q,13::16]
        active=left!=right
        result=hist[q+7][:,e%n]
        basecue=hist[q,14::16]
        derivative=a['cue'][m,1]
        suggested=np.where(derivative==0,ties[:,:,2],np.sign(derivative)*goal(i))
        alt=np.where(suggested==basecue,result,-result)
        control.append(np.mean((alt==goal(i))[active]))
        far.append(np.mean((a['listener'][m,1]-hist[65:,::16])**2))
    return np.array([live,control,far])
def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worlds':
        for i in map(int,sys.argv[2:]):
            verify(i); print('Original training verified',i,flush=True)
        return
    z=json.loads((BASE/'summary.json').read_text())
    samples=np.random.default_rng(921).choice(12,size=(20000,12))
    both=[]
    for j,n in enumerate(['16','80']):
        rows=np.stack([verify(i,'--quick' not in sys.argv) for i in range(j,24,2)])
        both.append(rows)
        print('Checked worlds',n,flush=True)
    both.append(both[1]-both[0])
    for n,rows in zip(['16','80','growth'],both):
        for col,(w,key) in enumerate([('First late','success'),('Check First','inform'),('Check First','far')]):
            for m in range(6):
                for diff in [False,True]:
                    v=rows[:,col,m].copy()
                    if diff:v-=rows[:,col,0]
                    a=z[n][w][('diff ' if diff else '')+key][m]
                    close(v,a['values'],atol=1.e-12)
                    close([v.mean(),*np.percentile(v[samples].mean(1),[2.5,97.5])],[a[c] for c in ('mean','lo','hi')],atol=1.e-12)
    print('Independent primary checks matched')
if __name__=='__main__':main()
