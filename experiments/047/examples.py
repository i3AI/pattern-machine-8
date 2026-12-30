from score import *


def examples(a,mode):
    cfg=config(int(a['seed']))
    partner=cfg['partner']
    x=a['raw'][96:].astype(float)
    x[:16]=x[:16]*cfg['c'][:,None]+x[:16,partner]*cfg['s'][:,None]
    key=lambda m,k:a[mode+'_'+m+'_'+k][-32:]
    loss=lambda m:(key(m,'sample')[:,:,1]-x[:,:,64])**2
    saving=loss('Direct')-loss('Shared36')
    i=int(np.where(partner!=np.arange(N))[0][0])
    extreme=lambda l:tuple(map(int,np.unravel_index(l,saving.shape)))
    choices=[(t,i) for t in [0,3,11,15,16,31]]+[extreme(saving.argmax()),extreme(saving.argmin())]
    out=[]
    for t,u in choices:
        rows=[]
        for m in METHODS:
            k=mode+'_'+m+'_'
            at=t+(16 if mode=='Live' else 0)
            v=dict(pred=key(m,'sample')[t].tolist(),links=key(m,'links')[t].tolist())
            def mapping(z):
                if m=='Direct' or z<0:return np.column_stack(identity(N)).tolist()
                return np.column_stack([a[k+'pair'][z],a[k+'cs'][z]]).tolist()
            v.update(before=mapping(at-1),after=mapping(at))
            if m!='Direct':
                if m=='Known':offers=cfg['known'][:,None]
                else:offers=np.column_stack([cfg[m[-2:]][16+t],np.array(v['before'])[:,0].astype(int)])
                v.update(offers=offers.tolist(),gain=a[k+'gain'][at].tolist())
            rows.append(v)
        out.append(dict(t=int(96+t),u=u,truth=(partner if t<16 else np.arange(N)).tolist(),
                   target=x[t,:,np.array(Q)+7].tolist(),inputs=[x[t,:,q:q+4].tolist() for q in Q],variants=rows))
    return out


if __name__=='__main__':
    records={}
    for case in CASES:
        records[case]={}
        for s in SEEDS:
            a=load(s,case)
            records[case][s]={m:examples(a,m) for m in MODES}
    (BASE/'examples.json').write_text(json.dumps(records,separators=(',',':'),allow_nan=False))
