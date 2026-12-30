"""Replay every archive, then independently check shifts, distances, listeners and timing."""
import json,sys
import numpy as np
from pm8.unit import quant,bias,ridge,features
from pm8.recall import Recall,detect
from run import BASE,SEEDS,DOMAINS,SPEEDS,TRAIN,simulate,BLOCK
from score import load,queries,summarize
from diagnose import summarize as diagnostic


def check(a):
    x,t,starts=a['x'],a['times'],a['starts']
    z=x[t]
    rows,i,y,match=queries(a)
    idx={tuple(r):j for j,r in enumerate(rows.tolist())}
    learn=set(map(tuple,a['rows'][:TRAIN,:2].tolist()))
    assert len(learn)==48
    ends=np.arange(TRAIN,len(a['rows']))*8+6
    for j,(m,off,group,rep) in enumerate(rows):
        assert ((m,off) in learn)==(group==1)
        assert (off>=8)==(group==2)
        if group==0:
            assert m//2==off%4
        p=idx[m^1,off,group,rep]
        def bridge(k):
            a0=ends[k]
            return x[starts[a0-2]+1:starts[a0]]
        np.testing.assert_array_equal(bridge(j),bridge(p))
        assert t[i[j]]<starts[ends[j]]<=t[i[j]+1]
        assert (a['levels'][ends[j]]!=a['levels'][ends[p]]).any()
    # Reconstruct every short prediction and all available training label limits.
    stop=int(a['stop'])
    assert t[stop-1]<a['cut']
    for stage in range(1,stop//BLOCK+1):
        s=stage*BLOCK
        end=len(t) if s==stop else s+BLOCK
        w=ridge(bias(z[s-BLOCK:s-1]),z[s-BLOCK+1:s])
        np.testing.assert_allclose(bias(z[s:end])@w,a['issued'][s:end],atol=1e-10)
    np.testing.assert_array_equal(a['error'][BLOCK:],quant((z[BLOCK:]-a['issued'][BLOCK-1:-1])/8))
    used=a['neighbors'][2*BLOCK:]
    ceiling=np.minimum(np.arange(2*BLOCK,len(t))//BLOCK*BLOCK,stop)
    assert ((used>=0)&(used+1<ceiling[:,None,None])&(used%BLOCK!=BLOCK-1)).all()
    expected=quant(a['error'][used+1].mean(2))
    np.testing.assert_array_equal(expected,a['sent'][2*BLOCK:,:4])
    np.testing.assert_array_equal(a['sent'][2*BLOCK:,4],a['sent'][2*BLOCK-1:-1,0])
    # Reconstruct the four search spaces without the implementation's dot-product search.
    ids=np.arange(len(z))
    absolute=z[np.maximum(0,ids[:,None]-np.arange(6))]
    delta=absolute[:,:-1]-absolute[:,1:]
    fixed=x[t[:,None]-8*np.arange(6)]-z[:,None]
    keys=(a['error'][ids[:,None]-np.arange(5)],quant(absolute/8),quant(delta/8),quant(fixed/8))
    bank=np.arange(stop-4*BLOCK,stop)
    bank=bank[bank%BLOCK!=BLOCK-1]
    for k,key in enumerate(keys):
        whole=np.rint((key+3)*10.5).reshape(len(t),-1).astype(np.int16)
        for j in i:
            distance=((whole[bank]-whole[j])**2).sum(1)
            wanted=bank[np.argsort(distance,kind='stable')[:5]]
            np.testing.assert_array_equal(np.sort(wanted),np.sort(a['neighbors'][j,k]))
    test=np.flatnonzero(t>=a['cut'])
    projected=(features(keys[1][test].reshape(len(test),-1))-a['projection_mu'])@a['projection_map']
    np.testing.assert_array_equal(quant(projected),a['sent'][test,5])
    # Independently refit each head including the original, then reconstruct forecasts.
    local=np.column_stack((z,np.roll(z,1,axis=0)))
    for j in range(9):
        if j==7:
            predicted=z[test]
        else:
            design=local if j==8 else np.column_stack((local,a['sent'][:,0 if j==6 else j]))
            chosen=bank if j!=6 else np.arange(2*BLOCK,3*BLOCK-1)
            head=ridge(bias(design[chosen]),z[chosen+1])
            np.testing.assert_allclose(head,a['base'] if j==8 else a['heads'][j],atol=1e-10)
            predicted=bias(design[test])@head
        np.testing.assert_allclose(predicted,a['pred'][test,j],atol=1e-10)
    # Independent loss calculation for primary and retained first listener.
    selected=rows[:,2]==0
    target=x[starts[ends[selected]]+1]
    err=np.linalg.norm(a['pred'][i[selected]]-target[:,None],axis=(0,2))**2
    return 1-err/err[-1]


def verify(seed,d):
    merged=None
    reports=json.loads((BASE/'summary.json').read_text())['results'][d]
    for speed,new in simulate(seed,d):
        a=load(seed,d,speed)
        for k,value in new.items():
            np.testing.assert_array_equal(a[k],value)
            assert np.isfinite(value).all()
        if merged is not None:
            for k in ('heads','base','rows','motifs','offsets'):
                np.testing.assert_array_equal(merged[k],a[k])
            np.testing.assert_array_equal(merged['x'][:a['cut']],a['x'][:a['cut']])
        merged=a
        np.testing.assert_allclose(check(a),reports[speed]['seeds'][seed-SEEDS.start],atol=1e-10)
        if speed=='fast':
            # Alter the entire unseen suffix from the first sample of a target transition.
            t=a['starts'][(TRAIN+40)*8+6]
            x=a['x'].copy()
            x[t:]=-x[t:]+3
            times,_=detect(x)
            n=np.searchsorted(times,t)
            np.testing.assert_array_equal(times[:n],a['times'][:n])
            alt=Recall().process(x,times,a['cut'])
            np.testing.assert_allclose(alt['pred'][:n],a['pred'][:n],atol=1e-10)
            assert not np.allclose(alt['pred'][n:n+5],a['pred'][n:n+5])


if __name__=='__main__':
    if len(sys.argv)>1:
        for d in DOMAINS:
            verify(int(sys.argv[1]),d)
    else:
        assert len(list((BASE/'runs').glob('*.npz')))==80
        for d in DOMAINS:
            for v in SPEEDS:
                stored=json.loads((BASE/'summary.json').read_text())['results'][d][v]
                assert json.loads(json.dumps(summarize(d,v)))==stored
                assert json.loads((BASE/'diagnostic.json').read_text())[d][v]==diagnostic(d,v)
                assert stored['passed']
        print('80 archives, all paired summaries and exploratory checks verified')
