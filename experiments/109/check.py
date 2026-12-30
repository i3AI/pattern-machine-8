from score import *
from precheck import prior,close,equal
from algebra import direction

def check(i):
    k,n=cfg(i)
    x,v=world(i);a=load(i)
    assert a['loss'].shape==(7,NB-SWITCH,n)
    equal(a['cuts'],MUTE);equal(a['marks'],MARKS)
    equal(a['x'],x[a['t']][:,SITES])
    equal(a['y'],x[a['t']+1][:,SITES])
    equal(a['p'][:,:12],np.broadcast_to(a['p'][0,:12],(7,12,3)))
    equal(a['first'][-2],a['first'][-3])
    equal(a['A'][:,3],np.broadcast_to(a['A'][0,3],a['A'][:,3].shape))
    close(np.linalg.norm(a['A'],axis=(-2,-1)),1,atol=1e-14)
    equal(a['energy'][4:6],0)
    equal(a['loss'][4:6,MUTE-SWITCH],a['altloss'][4:6])
    b=SWITCH*B
    # Reconstruct source selection and the assignment crossing every section.
    for j,d in enumerate([4,8,4]):
        l,h=CUT[2*j:2*j+2]*64;t=np.arange(l+d+2,h-1)
        for r in range(n//16):
            e=r*16+16
            g=np.random.default_rng([110000+k,r,2*j])
            pol=np.random.default_rng([110000+k,r,20]).choice([-1.,1.],2)
            g.choice([-1.,1.],(h-l+20,16))
            noise=np.where(g.random((h-l,2))<.1,-1,1)[d+2:-1]
            src=x[t-d-2,e-d+(x[t-d-2,e-2]<0)]
            equal(x[(t+1)[:,None],[e%n,e-10]],np.column_stack([src,x[t-2,e-12]])*pol*noise)
    for m in range(7):
        states=a['snap'+str(m)]
        equal(states[0,:n],a['seedstate'][-1])
        if m!=5:
            pending=states[0,:n][:,[174,183]].reshape(n//2,2,2).transpose(0,2,1).reshape(-1,4)
            equal(pending,states[0,n:,179:183])
            equal(states[0,n:,183:],0)
        for z in states:
            q=z[:,:162].reshape(-1,9,9)
            close(q@q.transpose(0,2,1),np.broadcast_to(np.eye(9),q.shape),atol=2e-11)
        p,_,_,snap=prior.tower(x[b:b+65],states[0],6 if m==5 else 5,[],[1])
        equal(p,a['first'][m]);equal(snap,states[1:2])
        close(((p-x[b+1:b+65])**2).sum(0),a['loss'][m,0],atol=1e-11)
    if i<2:
        _,snap,probe,_,_=run(x[832*64:b+65],a['seedstate'][0],np.arange(129),[128])
        equal(snap[-1],a['seedstate'][-1])
        rng=np.random.default_rng([110000+k,109,2])
        for t,(X,G) in enumerate(probe[:-1]):
            shuffled=np.stack([col[rng.permutation(32)] for col in G.transpose(1,0,2)],axis=1)
            for m in [0,1,2,3]:
                v=a['A'][t,m]
                s,g=direction(v,X,shuffled if m==1 else G)
                close(a['parts'][t,m].sum(),s,atol=1e-10)
                if m<2:
                    y=v+.2*g/32
                    close(y/np.linalg.norm(y.reshape(-1,20),axis=1)[:,None,None],a['A'][t+1,m],atol=1e-11)
        for m in range(4):
            close(a['estimate'][m].sum(),direction(a['A'][-1,m],*probe[-1])[0],atol=1e-10)
    far=a['loss'][:,:128,::16].sum((1,2))/(8192*n/16)
    short=a['loss'][:,:128,6::16].sum((1,2))/(8192*n/16)
    muted=a['altloss'][:,:128,::16].sum((1,2))/(8192*n/16)
    first=((a['first']-x[b+1:b+65])**2).mean((1,2))
    return {'loss far':far,'loss gain far':far-far[0],'loss gain joint':.5*(far+short-far[0]-short[0]),
        'mute loss far':muted-far,'actual':(first[5]-first[:4])/2}

def main():
    z=json.loads((BASE/'summary.json').read_text())
    choices=np.random.default_rng(919).choice(12,(20000,12))
    for j,n in enumerate(['16','80']):
        rows=[check(i) for i in range(j,24,2)]
        for key in rows[0]:
            v=z[n]['Proposal' if key=='actual' else 'Primary'][key]
            for m,y in enumerate(np.array([r[key] for r in rows]).T):
                close(y,v[m]['values'],atol=1e-12)
                close([y.mean(),*np.quantile(y[choices].mean(1),[.025,.975])],[v[m][k] for k in ('mean','lo','hi')],atol=1e-12)
        print('Verified',n,flush=True)
if __name__=='__main__':main()
