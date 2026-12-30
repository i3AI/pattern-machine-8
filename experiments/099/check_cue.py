from score import *
def check(i,m):
    k,o,d=config(i);inp=world(k,o,d);x=inp[0]
    pred,_,_,_,log=compute(k,d,inp,m,True)
    rec=np.load(BASE/'cue'/f'{i:02d}.npy')
    for index,j in enumerate([0,2,4]):
        blocks=np.arange(CUT[j+1]-32,CUT[j+1]);op=log[blocks]
        q=op[:,:,:162].reshape(len(blocks),16,2,9,9)
        def step(h,cur,Q,addr,flip=False):
            v=h.copy()
            v[:,:,0]=cur
            v[:,:,5:]=np.roll(h[:,:,5:],1,axis=1)
            l=(cur>=0).astype(int)
            if flip:l[:,14]=1-l[:,14]
            return (Q[addr[:,None],np.arange(16),l]@v[...,None])[...,0]
        h=op[:,:,164:]
        states=[]
        for t in range(64):
            states.append(h)
            h=step(h,x[blocks*64+t],q,np.arange(len(q)))
        idx=np.repeat(np.arange(32),62)[:-1];off=np.tile(np.arange(62),32)[:-1]
        t=blocks[idx]*64+off+2
        y=x[t+1,0]
        wait=delay(o,j)
        alt=y*x[t-d-wait,16-d]*x[t-d+1-wait,17-d]
        for test in [0,1]:
            h=np.array(states)[off,idx]
            u=x[t-2].copy()
            if not test:u[:,14]*=-1
            h=step(h,u,q,idx,bool(test))
            for v in (t-1,t):h=step(h,x[v],q,idx)
            p=h[:,0,0]*op[idx,0,162]+op[idx,0,163];v=pred[t,0]
            measured=[((v-y)**2).mean(),((p-y)**2).mean(),((v-alt)**2).mean(),((p-alt)**2).mean(),((p-v)*(alt-y)).mean()]
            np.testing.assert_allclose(rec[m,index,test],measured,atol=1e-9,rtol=0)
if __name__=='__main__':
    for i in (0,3):
        for m in range(4):check(i,m)
    print('Independent full-ring cue flips checked')
