from score import *
from precheck import reference,close,old
def verify(i):
    k,n=cfg(i)
    a=load(i);x,s=world(i);init=initial(i,s)
    np.testing.assert_array_equal(x[a['t']][:,[0,6,14]],a['x'])
    np.testing.assert_array_equal(x[a['t']+1][:,[0,6,14]],a['y'])
    assert len(a['t'])==45
    for m in range(8):
        z=a['stats'][m]
        assert np.all(z[:,depth(m):]==0)
        for l in range(1,depth(m)+1):
            count=(n>>l)*4*((64>>l)-1)
            assert np.all(z[:,l-1,0]==count)
            assert np.max(z[:,l-1,4]/count)<=1+1e-12
            assert np.max(z[:,l-1,3]-z[:,l-1,8])<1e-7
        for p in a['snap'+str(m)]:
            q=p[:,:162].reshape(-1,9,9)
            close(q@q.transpose(0,2,1),np.broadcast_to(np.eye(9),q.shape),atol=2e-11)
        for idx in (0,1,2,3,4):
            assert a['marks'][idx]==[1,2,769,833,1665][idx]
        if m==4:
            for q in a['snap4']:np.testing.assert_array_equal(q[n:,:170],init[n:,:170])
    altered=a['cutp'][0,:,:,0]
    base=a['p'][0,-20:,0];y=a['y'][-20:,0]
    diff=(altered-y)**2-(base-y)**2
    for j in range(5):
        for l in range(2):
            col=4*j+2*l
            assert diff[l,col]>=diff[l,col+1]
    # Compare live scores in every controlled group to independent targets.
    for j,d in enumerate([4,8,4]):
        l,h=CUT[2*j:2*j+2]*64;t=np.arange(l+d+2,h-1)
        for r in range(n//16):
            e=r*16+16
            g=np.random.default_rng([100000+k,r,2*j])
            pol=np.random.default_rng([100000+k,r,20]).choice([-1.,1.],2)
            g.choice([-1.,1.],(h-l+20,16))
            noise=np.where(g.random((h-l,2))<.1,-1,1)[d+2:-1]
            src=x[t-d-2,e-d+(x[t-d-2,e-2]<0)]
            np.testing.assert_array_equal(x[(t+1)[:,None],[e%n,e-10]],np.column_stack([src,x[t-2,e-12]])*pol*noise)
    if i<2:
        for m in range(8):
            if m in (0,3):checkpoints=tower(x,init,m,[],[768,832,1664,2431])[3]
            for t in [1,768,832,1664,2431]:
                # Restart from stored maps at block one where possible.
                if t==1:before=a['snap'+str(m)][0]
                else:
                    # The full history replay covers all other models. Check
                    # a varied upper objective at late times and boundaries.
                    if m not in (0,3):continue
                    before=checkpoints[[768,832,1664,2431].index(t)]
                b=x[t*64:t*64+65]
                p,stats,next_state,*_=reference(m,b,before)
                close(stats,a['stats'][m,t],atol=1e-8,rtol=1e-9)
                expected=a['snap'+str(m)][np.flatnonzero(a['marks']==t+1)[0]]
                close(next_state,expected,atol=1e-9,rtol=1e-9)
                err=(p-b[1:])**2
                count=63 if t==2431 else 64
                close(err[:count].sum(0),a['loss'][m,t],atol=1e-9)
                if t==2431:
                    for v in range(2):
                        cut=reference(m,b,before,v)
                        z=(cut[:-1]-b[1:-1])**2
                        for q,idx in enumerate((slice(0,None,16),slice(6,None,16),slice(None))):
                            close(z[:,idx].mean(1).sum(),a['altloss'][m,-1,v,q],atol=1e-10)
        p,_=old.train(3,x,s,np.zeros((T,n),'u1'),np.array([0]))
        loss=(p-x[1:])**2;loss[CUT[1:]*64-1]=0
        np.testing.assert_array_equal(loss.reshape(NB,64,n).sum(1),a['loss'][7])
    # Primary window reconstructed without detail().
    ids=np.r_[736:768,2400:2432]
    far=a['loss'][:,ids,::16].sum((1,2))/(2*2047*(n//16))
    alt=a['altloss'][:,:,:,0][:,np.r_[0:32,128:160]].sum(1)/(2*2047)
    return far,alt-far[:,None]
def main():
    z=json.loads((BASE/'summary.json').read_text())
    sample=np.random.default_rng(918).choice(12,(20000,12))
    def check(v,q):
        close(v,q['values'],atol=1e-12)
        close([v.mean(),*np.percentile(v[sample].mean(1),[2.5,97.5])],[q[k] for k in ('mean','lo','hi')],atol=1e-12)
    for j,n in enumerate(['16','80']):
        a,c=zip(*[verify(i) for i in range(j,24,2)])
        a=np.stack(a);c=np.stack(c)
        u=z[n]['Four late']
        for m in range(8):
            check(a[:,m],u['far mse'][m]);check(a[:,m]-a[:,0],u['far mse gain'][m])
            for l in range(depth(m)):check(c[:,m,l],u['far mse cut'+str(l)][m])
        print('Verified',n,flush=True)
if __name__=='__main__':main()
