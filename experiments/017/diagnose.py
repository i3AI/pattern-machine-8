"""Pre-specified after the primary result. No changes to primary fits."""
from copy import deepcopy
import json
import numpy as np
from run import world,block,Circuit,B,K,BASE,SEEDS,DOMAINS,MODELS
from score import load,LOCAL,TIMING

ARMS=('updating','source_fixed','upper_fixed','both_fixed')


def diagnose(seed,d):
    w=world(seed,d,'fast')
    c=Circuit(w['x'][:B])
    for j in range(1,K):
        block(c,w,j)
        if j==5:
            early=c.readers["timing"].weights
    r=load(seed,d,'fast')
    arms=[]
    for arm in ARMS:
        cf=deepcopy(c)
        if arm in ('source_fixed','both_fixed'):
            cf.source.fit=lambda x: None
        if arm in ('upper_fixed','both_fixed'):
            cf.slow['change'].fit=lambda y: None
        rows=[]
        for j in range(K,K+3):
            h=block(cf,w,j)
            t=slice(j*B,(j+1)*B)
            if arm=='updating':
                np.testing.assert_array_equal(h['pred'].astype('f'),r['pred'][(j-8)*B:(j-7)*B])
            reader=cf.readers["timing"]
            sel=reader.pulse.astype(int)
            frozen=np.einsum("ni,nij->nj",reader.x,np.stack(early)[sel])
            frozen_error=((w["y"][t]-frozen)**2).sum()/2
            e=w['onset'][t]
            p=h['pulses'][:,0]
            losses=((h['pred'][:,[0,-1]]-w['y'][t,None])**2).mean(-1).sum(0)
            rows.append([*losses,r['loss'][j-1,LOCAL],r['loss'][j-1,TIMING],p[e].mean(),
                         e[p].mean(),h['thresholds'][0],frozen_error])
        arms.append(rows)
    return arms


if __name__=='__main__':
    out={}
    for d in DOMAINS:
        z=np.array([diagnose(s,d) for s in SEEDS])
        a=z[:,:,1:,:4].sum(2)
        gap=(a[:,:,3:]-a[:,:,:2])/a[:,:,2:3]
        print(d,'later gain against registered timing, updating then original',gap.mean(0))
        print('recall, precision, threshold by block',np.median(z[:,0,:,4:7],0))
        print('original minus frozen Timing',((z[:,0,1:,7].sum(1)-a[:,0,1])/a[:,0,2]).mean())
        out[d]=z.tolist()
    (BASE/'diagnostic.json').write_text(json.dumps(dict(arms=ARMS,seeds=list(SEEDS),
        columns=['live_loss','first_loss','local_loss','timing_loss','recall','precision','threshold','frozen_timing_loss'],
        results=out),indent=1)+'\n')
