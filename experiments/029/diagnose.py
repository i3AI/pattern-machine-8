"""Change the second feature of the same calibrated reader. Never select endpoints."""
import sys,json
import numpy as np
from score import SEEDS,CELLS,load,score,clean,ci
from run import BASE,N,learner,outputs,METHODS


def file(s,*cell):
    return BASE/'diagnostics'/('_'.join(map(str,[s,*cell]))+'.npz')


def measure(a,s):
    t,b=a['times'],a['bounds']
    p,log=learner(s,a['x'][t],a['drive'][t],b,True)
    ix=a['query'].clip(min=0)
    np.testing.assert_array_equal(p[:,[1,2,5,9]].astype('f'),a['content'][:,[1,2,5,9]])
    np.testing.assert_allclose(p[:,3],p[:,1]-p[:,2],atol=1e-12)
    fields=outputs(a,t,b,p)
    q=score({**a,**fields,'forecast':p[ix],'state':log[ix],'content':p.astype('f'),'log':log})
    return dict(pred=p[ix,0],coeff=log[ix,5:7],probe=fields['probe_gain'][:,0],
                saved=q['saved'][:,0],effect=q['effect'][:,0],ticks=fields['gains'][:,0])


def summarize(cell,main):
    with_data=[]
    for s in SEEDS:
        with np.load(file(s,*cell)) as a:with_data.append(dict(a))
    r=np.stack([q['saved'] for q in with_data])
    eff=np.stack([q['effect'] for q in with_data])
    other=np.asarray(main['rows']['saved'],float)
    diffs={METHODS[k]:ci(r[:,4]-other[:,4,k]) for k in [0,1,5]}
    return clean(dict(mean=r.mean(0),effect=eff.mean(0),diffs=diffs))


if __name__=='__main__':
    if len(sys.argv)>1:
        s=int(sys.argv[1])
        for cell in CELLS:
            np.savez_compressed(file(s,*cell),**measure(load(s,*cell),s))
    else:
        main=json.loads((BASE/'summary.json').read_text())['results']
        out={' '.join(cell):summarize(cell,main[' '.join(cell)]) for cell in CELLS}
        for k,r in out.items():
            print(k,np.round(np.array(r['mean'],float)[[4,7,10,11,12,13]]*100,1),np.round(np.array(r['diffs']['Residual'])*100,1))
        (BASE/'diagnostic.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
