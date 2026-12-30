"""Replay every contact, delayed score, transfer, private and combined forecast from the saved streams."""
import sys
from score import *


def solve(g):
    return np.linalg.solve(g[...,:-1,:-1]+np.eye(g.shape[-1]-1),g[...,:-1,-1:])[...,0]


def check(x,y):
    np.testing.assert_allclose(x,y,atol=1e-9,rtol=1e-10)


def replay(items):
    cfg=[setup(int(a['seed'])) for a in items]
    get=lambda k:np.concatenate([a[k] for a in items],axis=1)
    raw=get('raw').astype(float)
    pos=get('mapping')
    np.testing.assert_array_equal(pos,np.hstack([a['mapping'] for a in cfg]))
    assert np.all(pos[128:]==pos[0]) and np.all(np.sort(pos.reshape(-1,N),1)==np.arange(N))
    ranks=np.concatenate([a['ranks'] for a in cfg],axis=1)
    m=raw.shape[1]
    ids=np.arange(m)[:,None]
    own=ids%N
    start=ids-own
    windows=np.lib.stride_tricks.sliding_window_view(raw,4,axis=2)[:,:,:H]
    def empty(c):
        return dict(keep=np.vstack([a[c] for a in cfg]),score=np.zeros((m,2)),
                    slow=np.zeros((m,19,19)),past=np.zeros((m,N)),
                    edge=np.zeros((m,N,10,10)),top=np.zeros((m,4,4)),private=np.zeros((m,6,6)))

    def part(state,prefix,method,b,e):
        g=state['slow']
        edge=state['edge']
        table=state['past']
        lookup=lambda key:get(prefix+key)
        choice=lookup('choice')
        links=lookup('links')
        learn=method in ('Practice','Live','Fresh')
        if learn:weights=lookup('weights')
        if method in ('Inherit','Across'):frozen=get('transfer' if method=='Inherit' else 'across')[0]
        ref={k:[] for k in ('private','local','loss','sample','gain')}
        for t in range(b,e):
            u=(t-b)//2
            if t%2==0:
                # Independently enumerate the admissible addresses at each draw.
                allowed=np.ones((m,N),bool)
                allowed[ids,own]=False
                allowed[ids,state['keep']]=False
                opts=[]
                for r in ranks[t//2].T:
                    x=np.where(allowed)[1].reshape(m,-1)[ids[:,0],r]
                    opts.append(x)
                    allowed[ids[:,0],x]=False
                opts=np.stack(opts,1)
                if learn or method in ('Similar','Inherit','Across'):
                    prev=raw[t-1,:,-32:] if t else np.zeros((m,32))
                    z=prev[start+opts]
                    lag=[]
                    for offset in range(-4,5):
                        j=np.arange(max(0,-offset),min(32,32-offset))
                        a=prev[:,j+offset]
                        q=z[:,:,j]
                        a=a-a.mean(-1,keepdims=True)
                        q=q-q.mean(-1,keepdims=True)
                        den=np.linalg.norm(a,axis=-1)[:,None]*np.linalg.norm(q,axis=-1)
                        lag.append(np.divide(np.einsum('mk,mjk->mj',a,q),den,out=np.zeros_like(den),where=den>0))
                    vec=np.stack(lag,2)
                    features=np.concatenate([vec,abs(vec)],2)
                if learn:check(solve(g),weights[u])
                if method in ('Draw','Practice'):score=np.zeros((m,8))
                elif method=='Group':score=(pos[t,start+opts]//12==pos[t,:,None]//12).astype(float)
                elif method=='History':score=table[ids,opts]
                elif method=='Similar':score=np.max(abs(vec),2)
                else:score=(features*(solve(g) if learn else frozen)[:,None,:]).sum(2)
                select=choice[u]
                check(score[ids[:,0],select],np.max(score,1))
                if method in ('Draw','Practice','Group','History'):np.testing.assert_array_equal(select,score.argmax(1))
                chosen=opts[ids[:,0],select]
                c=np.column_stack([state['keep'],chosen])
                np.testing.assert_array_equal(c,links[u])
                edge[ids[:,0],chosen]=0
                if learn:feat=features[ids[:,0],select]
                gains=np.column_stack([state['score'],np.zeros(m)])
            moments=edge[ids,c]
            small=moments[...,[0,1,2,3,4,9],:][...,[0,1,2,3,4,9]]
            x=np.concatenate([np.ones((m,H,1)),windows[t]],2)
            z=windows[t,start+c]
            fit=solve(moments)
            d=(x@(fit[:,:,:5]-solve(small)).swapaxes(1,2))+((z@fit[:,:,5:,None])[...,0]).swapaxes(1,2)
            y=raw[t,:,7:]
            local=(x@solve(state['private'])[...,None])[...,0]
            residual=y-local
            error=residual-(d@solve(state['top'])[...,None])[...,0]
            gain=(d*(2*residual[:,:,None]-d)).mean(1)
            for k,v in [('private',(residual**2).sum(1)),('local',local[:,Q]),('gain',gain),
                        ('sample',y[:,Q]-error[:,Q]),('loss',(error**2).sum(1))]:
                ref[k].append(v)
            # Use saved, checked gains for exact tie behavior of the policy.
            gains=(gains*.95+saved[t-b])*.5
            v=np.concatenate([np.broadcast_to(x[:,None],(m,3,H,5)),z,np.broadcast_to(y[:,None,:,None],(m,3,H,1))],3)
            edge[ids,c]=.8*moments+v.swapaxes(2,3)@v
            for key,inp,target in [('top',d,residual),('private',x,y)]:
                v=np.concatenate([inp,target[...,None]],2)
                state[key]=.8*state[key]+v.swapaxes(1,2)@v
            if t%2:
                order=np.argsort(-gains,axis=1,kind='stable')[:,:2]
                state['keep']=c[ids,order]
                state['score']=gains[ids,order]
                target=saved[t-b,:,2]
                if learn:
                    v=np.column_stack([feat,target])
                    g*=.8
                    g+=v[:,:,None]*v[:,None,:]
                table*=.8
                table[ids[:,0],chosen]+=target
        for k,v in ref.items():
            expected=get(prefix.split('_')[0]+'_'+k) if k in ('private','local') else lookup(k)
            check(expected,v)
    old=empty('old')
    saved=get('practice_gain')
    part(old,'practice_','Practice',0,CUT)
    check(solve(old['slow']),get('transfer')[0])
    for cohort in METHODS:
        for method in METHODS[cohort]:
            prefix=cohort+'_'+method+'_'
            saved=get(prefix+'gain')
            part(copy.deepcopy(old) if cohort=='old' else empty('new'),prefix,method,CUT,T)


def audit(case):
    for j in range(0,20,4):
        items=[]
        for s in SEEDS[j:j+4]:
            a=load(s,case)
            assert a['seed']==s and a['case']==case
            with np.load(name(s,CASES[1-CASES.index(case)])) as z:
                np.testing.assert_array_equal(a['across'],z['transfer'])
            items.append(a)
        replay(items)
        print(case,j,'verified',flush=True)


def stats():
    assert len(list((BASE/'runs').glob('*.npz')))==40
    out=json.loads((BASE/'summary.json').read_text())
    for case in CASES:
        items=[load(s,case) for s in SEEDS]
        for c in METHODS:
            for p,(b,e) in PHASES.items():
                v=slice(b-CUT,e-CUT)
                d=out[case][c]['phase'][p]
                scores=np.array([[1-a[c+'_'+m+'_loss'][v].sum()/a[c+'_private'][v].sum() for m in METHODS[c]] for a in items])
                check(scores,d['values'])
                for k,(i,j) in enumerate(PAIRS[c]):
                    x=scores[:,i]-scores[:,j]
                    lo,hi=np.percentile(np.mean(x[BOOT],axis=1),[2.5,97.5])
                    check([x.mean(),lo,hi,sum(x>0),np.median(x),min(x),SEEDS[x.argmin()]],d['differences'][k])
    print('40 records, all scores and intervals verified')


if __name__=='__main__':
    if len(sys.argv)>1:
        if sys.argv[1]=='stats':stats()
        else:audit(sys.argv[1])
    else:
        stats()
        for case in CASES:audit(case)
