"""Reconstruct the streams, address histories, return paths and scored predictions."""
import sys,json
import numpy as np
from run import BASE,world,WORLDS,SEEDS,METHODS,RETURN,N
from pm8.trace import predict,FREEZE
from score import load,endings,summarize,WINDOWS,score
import diagnose

same=np.testing.assert_array_equal
close=lambda x,y:np.testing.assert_allclose(x,y,atol=1e-11,rtol=1e-10)


def check(a,d,s):
    for k,v in world(s,d).items():
        same(a[k],v)
    assert s==a['seed']
    combos=a['combos']
    pairs=8*combos[:,0]+combos[:,1]
    assert len(pairs)==2512 and np.all((a['durations']>=4)&(a['durations']<=8))
    assert np.all(a['m'][:N+8]==1) and np.all(a['m'][N+8:RETURN]==-1) and np.all(a['m'][RETURN:]==1)
    for b in (N,RETURN):
        assert len(set(pairs[b:b+8]))==8
        assert not set(pairs[:b]).intersection(pairs[b:b+8])
        for axis in combos[b:b+8].T:
            same(np.sort(axis),np.arange(8))
    base=np.sort(pairs[:48])
    assert len(set(base))==48
    for start,n in [(0,24),(N+8,24),(RETURN+8,4)]:
        for j in range(n):
            same(np.sort(pairs[start+48*j:start+48*(j+1)]),base)
    true=np.r_[0,a['durations'].cumsum()]
    endpoints=np.r_[a['begins'][1:],len(true)-1]-1
    c,q=combos.T
    f,g=a['f'][c],a['g'][q]
    if d=='tone':
        expected=(4*f*g*a['m'])[:,None]
    else:
        expected=np.column_stack((np.cos((f+g)*np.pi/4),np.sin((f+g)*np.pi/4)))*4*a['m'][:,None]
    close(a['levels'][endpoints],expected)
    same(endpoints-a['begins'],9+2*a['repeats'])
    t,i=endings(a)
    same(t,true[endpoints]-1)
    x=a['x']
    for k,v in predict(x,s).items():
        same(a[k],v)
    for k,v in diagnose.measure(a,s).items():
        with np.load(diagnose.file(s,d)) as r:
            same(r[k],v)
    times=a['times']
    diff=np.linalg.norm(np.diff(x,axis=0),axis=1)
    past=np.lib.stride_tricks.sliding_window_view(diff,64)[:-1]
    med=np.sort(past,axis=1)[:,31:33].mean(1)
    same(times,65+np.flatnonzero(diff[64:]>4*med))
    assert (a['source']<times).all()
    tick=np.arange(len(delta:=np.diff(x,axis=0)))
    j=times.searchsorted(tick,side='right')-1
    due=tick[(j>0)&(tick+1-times[j]==times[j]-times[j-1])]
    same(a['due'],due)
    same(a['pos'],j[due])
    same(i,j[t])
    assert (i[N-192:]>=FREEZE).all()
    # Independently reconstruct set membership, ignoring addresses recycled in between.
    for b in np.r_[np.arange(11,len(times),53),i[i>=10]]:
        active=set()
        if a['source'][b]>=0:
            for k in range(b-10,b-4):
                slot=a['slots'][k]
                if a['source'][k]<0:continue
                span=slice(k+1,b+1)
                if not np.any((a['slots'][span]==slot)&(a['source'][span]<0)):
                    active.add(slot)
        same(a['trace'][b][a['trace'][b]>=0],sorted(active))
    p=a['content']
    close(p[:,0]-p[:,1],4*np.einsum('ijk,ik->ij',a['reader'],a['z']))
    close(p[1:,2]-p[1:,1],p[:-1,0]-p[:-1,1])
    close(p[FREEZE:,3]-p[FREEZE:,1],4*np.einsum('ijk,ik->ij',a['frozen'][a['slots'][FREEZE:]],a['z'][FREEZE:]))
    assert not p[:,-1].any() and np.isfinite(p).all()
    delivery=np.zeros((len(delta),len(METHODS),x.shape[1]))
    delivery[due]=p[j[due]]
    for block in range(1,len(a['gains']),31):
        end=128*block
        span=slice(max(0,end-1024),end)
        design=delivery[span]
        fitted=design*a['gains'][block,:,None]
        check=((fitted-delta[span,None])*design).mean((0,2))+.001*a['gains'][block]
        close(np.delete(check,3),0)
    pred=delivery*a['gains'][tick//128,:,None]+x[:-1,None]
    error=((pred-x[1:,None])**2).sum(2)
    fc=np.zeros_like(p[i.clip(min=0)])
    fc[i>=0]=p[i[i>=0]]
    err=((fc+x[t,None]-x[t+1,None])**2).sum(2)
    scores=score(a)['saved']
    for k,h in enumerate([err[w] for w in WINDOWS]+[error[t[WINDOWS[1]]],error[t[WINDOWS[3]]],error]):
        ok=np.isfinite(scores[k])
        close(1-h[:,ok].sum(0)/h[:,-1].sum(),scores[k,ok])
    if s==SEEDS[0]:
        b=t[RETURN]
        y=x[:b+30].copy()
        y[b+1:]+=2.5
        r=predict(y,s)
        cut=i[RETURN]+1
        for key in ['times','content','z','reader','slots','trace']:
            same(a[key][:cut],r[key][:cut])
        same(a['gains'][:b//128+1],r['gains'][:b//128+1])


if __name__=='__main__':
    if len(sys.argv)>1:
        s=int(sys.argv[1])
        for d in WORLDS:
            check(load(s,d),d,s)
    else:
        for f in ['runs','diagnostics']:
            assert len(list((BASE/f).glob('*.npz')))==40
        for d in WORLDS:
            assert summarize(d)==json.loads((BASE/'summary.json').read_text())['results'][d]
            assert diagnose.summarize(d)==json.loads((BASE/'diagnostic.json').read_text())[d]
        print('Verified 40 lifetimes, 40 recency replays, all summaries and registered gates.')
