from score import *
def readout(x,q,op,state,keep=4):
    u=np.roll(state,1,axis=1)
    u[:,:,1:keep+1]=state[:,:,1:keep+1];u[:,:,0]=x
    a=q[np.arange(len(q))[:,None],np.arange(16),(x>=0).astype(int)]
    v=np.einsum('bsij,bsj->bsi',a,u)
    return u,v,v[:,:,0]*op[:,:,162]+op[:,:,163]
def test(i):
    k,o,d=config(i);z=load(i);inp=world(k,o,d);x=inp[0]
    ids=np.concatenate([np.arange(CUT[j+1]-32,CUT[j+1]) for j in (0,2,4)])
    u=ids[:,None]*64+np.arange(64)
    outputs=[]
    for m in [0,1,2,3]:
        p,dp,pick,st,log=compute(k,d,inp,m,True)
        same=lambda a,b:np.testing.assert_allclose(a,b,rtol=0,atol=1e-9)
        same(p[z['t']][:,SITES],z['p'][m])
        op=log[ids];q=op[:,:,:162].reshape(len(ids),16,2,9,9)
        h=op[:,:,164:]
        current=[]
        for t in range(64):
            a,h,v=readout(x[u[:,t]],q,op,h)
            same(v,p[u[:,t]])
            current.append((a,h))
        results=[]
        for j in range(3):
            blocks=np.arange(j*32,(j+1)*32)
            b=np.repeat(blocks,62)[:-1]
            l=np.tile(np.arange(2,64),32)[:-1]
            t=u[b,l];wait=delay(o,j*2)
            src1=x[t-d-wait,16-d];src2=x[t-d+1-wait,17-d]
            y=x[t+1,0];alt=y*src1*src2
            live=p[t,0]
            inps=np.stack([r[0] for r in current])[l-2,b,14]
            out=np.stack([r[1] for r in current])[l-2,b,14]
            assert np.array_equal(inps[:,0],x[t-2,14])
            one=[]
            for change in ('reading','map'):
                new=inps.copy()
                if change=='reading':new[:,0]*=-1
                flipped=np.einsum('bij,bj->bi',q[b,14,(inps[:,0]<0).astype(int)],new)
                delta=flipped[:,5:]-out[:,5:]
                for site,time in [(15,t-1),(0,t)]:
                    v=np.einsum('bij,bj->bi',q[b,site,(x[time,site]>=0).astype(int),:,5:],delta)
                    delta=v[:,5:]
                switched=live+v[:,0]*op[b,0,162]
                losses=np.stack([(live-y)**2,(switched-y)**2,(live-alt)**2,(switched-alt)**2],1)
                score=.5*(losses[:,1]-losses[:,0]-losses[:,3]+losses[:,2])
                same(score,(switched-live)*(alt-y))
                one.append([*losses.mean(0),score.mean()])
            results.append(one)
        outputs.append(results)
    np.save(BASE/'cue'/f'{i:02d}.npy',np.array(outputs))
    print('Cue',i,flush=True)
def summary():
    a=np.stack([np.load(BASE/'cue'/f'{i:02d}.npy') for i in range(48)]).reshape(12,2,2,4,3,2,5)
    assert np.max(abs(a[:,:,:,3,:,1,-1]))<1.e-10
    z={}
    for d in [4,8]:
        for w in [2,6]:
            y=np.mean([np.take(a[:,d//4-1,o],[j//2 for j in visits(o,str(w))],axis=2).mean(2) for o in [0,1]],0)
            rec=z[f'{d}-{w}']=dict(mse=y.mean(0).tolist(),effect=[[stat(y[:,m,j,4]) for j in range(2)] for m in range(4)])
            contrast=[]
            for seed in range(12):
                per=[]
                for o in (0,1):
                    f=load(4*seed+2*(d//4-1)+o)['flip']
                    v=np.mean([f[:3,CUT[j+1]-32:CUT[j+1],:,w,0].mean(1) for j in visits(o,str(w))],0)
                    per.append(v[:,0]-v[:,1])
                contrast.append(np.mean(per,0))
            rec['contrast']=[stat(x) for x in np.array(contrast,dtype=float).T]
            print(d,w,'Probe selected minus unused mean squared change',rec['contrast'][0]['mean'])
    (BASE/'cue.json').write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    if len(sys.argv)>1:
        for i in map(int,sys.argv[1:]):test(i)
    else:summary()
