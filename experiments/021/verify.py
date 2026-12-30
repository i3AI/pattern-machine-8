"""Replay both clocks and independently reconstruct paths, credit timing and effects."""
import json,sys
import numpy as np
from pm8.unit import quant
from pm8.cascade import Cascade
from run import BASE,SEEDS,DOMAINS,LAWS,RULES,world,simulate,learn,TEST,CUT,B,BASELINE
from score import load,summarize
from diagnose import weights, summarize as diagnostic


def verify_data(w,law):
    for level,signed in [('l',law=='both'),('h',law!='blend')]:
        signs=w[level+'s']
        assert (signs[:CUT].prod(1)==1).all() and (signs[CUT:].prod(1)==-1).all()
        assert len(np.unique(signs[CUT:],axis=0))==32
        u=signs[:,0]==signs[:,1]
        v=signs[:,2]==signs[:,3]
        pair=w[level+'p']
        truth=np.zeros_like(signs,dtype=float)
        if signed:
            truth[np.arange(len(u)),pair[(u!=v).astype(int)]]=np.where(u,1.,-1.)
        else:
            for vote in (u,v):
                truth[np.arange(len(u)),pair[(~vote).astype(int)]]+=.5
        np.testing.assert_array_equal(truth,w['a' if level=='l' else 'b'])
    for d in DOMAINS:
        s=w['streams'][d]
        low=(w['a'][:,:,None]*s['clean']).sum(1)
        ns=np.arange(5,len(low))
        final=sum(low[ns-j]*w['b'][ns,j,None] for j in range(6))
        np.testing.assert_allclose(final+s['noise'][ns],s['y'][ns],atol=1e-12)


def verify_record(w,t,a):
    # Recover actual forward messages and delayed credit from absolute source indices.
    stream=w['streams'][t]
    for k,name in enumerate(RULES):
        for j in range(16):
            origins=np.arange(B*j,B*(j+1))
            if j:
                low,up=[weights(a['states'][k,j-1,l],w[cue][origins])
                        for l,cue in enumerate(('lo','hi'))]
            else:
                low=up=np.full((B,6),1/6)
            np.testing.assert_allclose(up,a['routes'][k,j],atol=1e-6)
            raw=(low[:,:,None]*stream['x'][origins]).sum(1)
            np.testing.assert_array_equal(quant(raw).astype('f'),a['messages'][k,j])
            if k==3:
                wanted=quant(stream['hidden'][origins[:-5]])
            else:
                future=origins[:-5,None]+np.arange(6)
                indices=(np.arange(6)-(1 if k==2 else 0))%6
                coeff=up[future-origins[0],indices]
                if k==1:
                    coeff=np.ones_like(coeff)
                truth=(stream['y'][future]*coeff[:,:,None]).sum(1)
                wanted=quant(truth/np.sqrt(np.mean(truth**2)))
            np.testing.assert_array_equal(wanted.astype('f'),a['returns'][k,j])
    for k in range(6):
        for level,cue,arr in ((0,'lo','lows'),(1,'hi','highs')):
            j=5 if (k==5 or (k==4 and level==1)) else 15
            saved=a['states'][k if k<4 else 0,j,level]
            np.testing.assert_allclose(weights(saved,a[cue]),a[arr][k],atol=1e-10)
    for d in DOMAINS:
        x=a[d+'_x']
        target=w['streams'][d]['y'][CUT+5:]
        np.testing.assert_array_equal(target,a[d+'_target'])
        # Rebuild every forecast using independently grouped vectors.
        inter=np.einsum('knt,ntd->knd',a['lows'],x)
        inter[:6]=quant(inter[:6])
        np.testing.assert_array_equal(inter[:6],a[d+'_hidden'])
        pred=sum(inter[:,TEST-j]*a['highs'][:,TEST,j,None] for j in range(6)).transpose(1,0,2)
        preds=a[d+'_pred']
        np.testing.assert_allclose(pred,np.delete(preds,BASELINE,axis=1),atol=1e-12)
        baseline=sum(x[TEST-j,k]*a['base'][6*j+k] for j in range(6) for k in range(6))
        np.testing.assert_allclose(baseline,preds[:,BASELINE],atol=1e-12)
        for edit,(u,v) in enumerate(a['edits'].transpose(0,2,1)):
            src=TEST-u
            if edit==1:
                assert not np.isin(v,w['lp']).any()
            if edit==2:
                assert not np.isin(u,w['hp']).any()
            before=(a['lows'][:,src,:,None]*x[src]).sum(2)
            after=before+a['lows'][:,src,v,None]*a[d+'_step']
            change=after-before
            change[:6]=quant(after[:6])-quant(before[:6])
            delta=(change*a['highs'][:,TEST,u,None]).transpose(1,0,2)
            edited=a[d+'_changed'][edit]-preds
            np.testing.assert_allclose(delta,np.delete(edited,BASELINE,axis=1),atol=1e-10)
            np.testing.assert_allclose(edited[:,BASELINE],a['base'][6*u+v,None]*a[d+'_step'],atol=1e-10)
            assert (np.linalg.norm(edited[:,-1],axis=1)>.01).all() if not edit else np.abs(edited[:,-1]).max()<1e-10


def verify(s):
    for law in LAWS:
        w=world(s,law)
        verify_data(w,law)
        for t in DOMAINS:
            a=load(s,law,t)
            assert a['seed']==s
            for k,x in simulate(w,t).items():
                assert np.isfinite(x).all()
                np.testing.assert_array_equal(x,a[k])
            verify_record(w,t,a)
            # Ordinary fitting takes no second stream, hidden parameter or privileged target.
            src=w['streams'][t]
            y=src['y'].copy()
            y[8*B:]+=1.1
            _,_,perturbed=learn(w['lo'],w['hi'],src['x'],y,None,'routed')
            for ix,k in enumerate(('states','returns','messages','routes'),1):
                stop=9 if k in ('messages','routes') else 8
                np.testing.assert_array_equal(a[k][0,:stop],perturbed[ix][:stop].astype(a[k].dtype))
                assert (a[k][0,stop:]!=perturbed[ix][stop:].astype(a[k].dtype)).any()
            y=src['y'].copy()
            y[CUT:]+=12
            _,_,frozen=learn(w['lo'],w['hi'],src['x'],y,None,'routed')
            np.testing.assert_array_equal(frozen[1],a['states'][0])


if __name__=='__main__':
    if len(sys.argv)>1:
        verify(int(sys.argv[1]))
    else:
        assert len(list((BASE/'runs').glob('*.npz')))==120
        for law in LAWS:
            for t in DOMAINS:
                table=json.loads((BASE/'summary.json').read_text())['results'][law][t]
                assert json.loads(json.dumps(summarize(law,t)))==table
                fail=[k for k,passed in table['gates'].items() if not passed]
                assert fail==(['pitch_reader','motion_reader'] if law=='both' else [])
                for i,s in enumerate(SEEDS):
                    a=load(s,law,t)
                    for d in DOMAINS:
                        err=a[d+'_pred']-a[d+'_target'][:,None]
                        total=np.linalg.norm(err,axis=(0,2))**2
                        np.testing.assert_allclose(1-total/total[BASELINE],table['results'][d]['seeds'][i],atol=1e-10)
        for t in DOMAINS:
            assert json.loads((BASE/'diagnostic.json').read_text())[t]==diagnostic(t)
        print('120 archives, transfer forecasts, decisions and scale diagnostics verified')
