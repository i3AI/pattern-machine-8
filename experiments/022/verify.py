"""Replay every lifetime and independently trace its delayed learning and readouts."""
import json
import sys
import numpy as np
from run import N,CUT,END,B,SEEDS,DOMAINS,METHODS,AGES,BASE,world,simulate,run,pack
from score import load,summarize
from diagnose import weights,summary
from pm8.unit import quant

close=np.testing.assert_allclose
same=np.testing.assert_array_equal


def mix(weights,inputs):
    return (weights[:,:,None]*inputs).sum(1)


def windows(v):
    return np.stack([v[5-j:len(v)-j] for j in range(6)],1)


def check_world(w):
    for k in ('lo','hi'):
        c=w[k]
        signs=c['signs']
        assert np.all(signs[:CUT+5].prod(1)==1)
        assert np.all(signs[CUT+5:].prod(1)==-1)
        assert len(np.unique(signs[CUT+5:],axis=0))==32
        read=signs.copy()
        if k=='lo':
            read[20*B+5:]=read[20*B+5:][:,[0,1,4,3,2,5]]
        same(read,c['read'])
        a=signs[:,0]==signs[:,1]
        b=signs[:,2]==signs[:,3]
        expected=np.zeros_like(signs)
        expected[np.arange(len(a)),c['slots'][(a!=b).astype(int)]]=2*a-1
        same(expected,c['w'])
    for s,offset in zip([w['train'],*w['test']],[0,CUT,CUT]):
        a=w['lo']['w'][offset+5:offset+5+len(s['x'])]
        b=w['hi']['w'][offset+10:offset+5+len(s['x'])]
        close(mix(b,windows(mix(a,s['x']))),s['informed'][5:],atol=1e-11)
    low,loud=w['test']
    close(low['truth']*1.75,loud['truth'],atol=1e-12)
    close(low['y']-low['truth'],loud['y']-loud['truth'],atol=1e-12)
    close(loud['informed'][5:]-low['informed'][5:],.75*low['truth'][5:],atol=1e-12)
    # The two block-13 causes share all observations and differ only in outcome.
    i=w['first']
    t=12*B+i
    slots=np.abs(w['hi']['w'][5+12*B:6+t]).argmax(1)
    assert (slots[:-1]>np.arange(i)).all() and slots[-1]<=i
    close(w['train']['y'][12*B:t],w['twin'][:i])
    close(w['train']['y'][t]-w['twin'][i],w['train']['truth'][t]*(1-1/1.75))


def audit(a,w,m):
    name=METHODS[m]
    states=a['states'][m]
    tr=w['train']
    def read(q,i,k):
        if i<0:
            return np.full(q.shape,1/6.)
        return weights(states[i,k],q)
    prev=np.zeros((5,tr['x'].shape[-1]))
    for i in range(N):
        t=slice(B*i,B*(i+1))
        lo,hi,x,y=(tr[k][t] for k in ('lo','hi','x','y'))
        lower=read(lo,i-1,0)
        v=mix(lower,x)
        issued=quant(v)
        same(pack(issued),a['messages'][m,i])
        h=windows(np.vstack([prev,issued]))
        prev=issued[-5:]
        upper=read(hi,i-1,1)
        for j,k in enumerate([i+1,*AGES]):
            out=a['pred'][m,i,:,j]
            if k<=i+1 and (j==0 or k<=i):
                p=mix(upper if j==0 else read(hi,k-1,1),h)
                close(p,out,atol=1e-6)
            else:
                assert not out.any()
        if name=='freeze' and i>=12:
            same(states[i,0],states[11,0])
            assert (a['returns'][m,i]==255).all()
        else:
            credit=np.zeros_like(y[:-5])
            for age in range(6):
                cut=slice(age,age+len(credit))
                credit+=upper[cut,age,None]*y[cut]
            same(pack(quant(credit/np.sqrt((credit*credit).mean()))),a['returns'][m,i])
        new=read(lo,i,0)
        if name=='matched':
            close(np.linalg.norm(mix(new,x)),np.linalg.norm(v),rtol=1e-10)
        if name=='weight':
            close((new*new).sum(1).mean(),1/6,rtol=1e-10)
        if name=='activity':
            close((mix(new,x)**2).mean(),1/6,rtol=1e-10)
    assert (a['gain'][m]>0).all()
    for u,s in enumerate(w['test']):
        h=windows(quant(mix(read(s['lo'],N-1,0),s['x'])))
        for j,k in enumerate([N,*AGES]):
            pred=mix(read(s['hi'][5:],k-1,1),h)
            close(a['transfer'][m,u,:,j],pred,atol=1e-6)


def verify(seed):
    for d in DOMAINS:
        w=world(seed,d)
        check_world(w)
        a=load(seed,d)
        assert a['seed']==seed
        for k,v in simulate(w).items():
            assert np.isfinite(v).all()
            same(a[k],v)
        same(a['states'][3,:12],a['states'][4,:12])
        for m in range(len(METHODS)):
            audit(a,w,m)
        # Shift all block-13 outcomes to the upstream-gain alternative.
        w['train']['y'][12*B:13*B]=w['twin']
        for m,name in enumerate(METHODS):
            alt=run(w,name)
            for k,stop in [('states',12),('gain',12),('pred',13),('messages',13)]:
                same(a[k][m,:stop],alt[k][:stop])
            assert (a['states'][m,12,1]!=alt['states'][12,1]).any()


if __name__=='__main__':
    if len(sys.argv)>1:
        verify(int(sys.argv[1]))
    else:
        assert len(list((BASE/'runs').glob('*.npz')))==40
        for d in DOMAINS:
            r=json.loads((BASE/'summary.json').read_text())[d]
            assert r==summarize(d)
            assert summary(d)==json.loads((BASE/'diagnostic.json').read_text())[d]
            for method in ('matched','weight'):
                assert r['comparisons'][method]['passed']==(d=='motion')
            for j,s in enumerate(SEEDS):
                w=world(s,d)
                a=load(s,d)
                for u,test in enumerate(w['test']):
                    y=test['y'][5:]
                    p=a['transfer'][:,u]
                    savings=1-np.linalg.norm(p-y[:,None],axis=(1,3))**2/np.linalg.norm(y)**2
                    close(savings,np.array(r['seeds'][j][-2+u])[:5],atol=1e-10)
        print('40 archives, 200 trajectories, scores, twin controls and diagnostics verified')
