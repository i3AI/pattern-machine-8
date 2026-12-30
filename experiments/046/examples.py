from score import *


def examples(a,c):
    cfg=config(int(a['seed']))
    truth=orientation(a,c)
    source=a['world'] if c in ('World','Both') else a['raw'][S:]
    x=truth.swapaxes(2,3)@source.astype(float)
    loss=lambda m:((a[c+'_'+m+'_sample'][:,:,:,1]-x[:,:,:,64])**2).sum(2)
    effect=loss('Direct')-loss('Shared')
    extreme=lambda v:tuple(map(int,np.unravel_index(v,effect.shape)))
    i=int(np.where(cfg['mask'])[0][0])
    j=int(np.where(~cfg['mask'])[0][0])
    rows=[]
    for t,u in [(0,i),(0,j),(3,i),(15,i),(16,i),(31,i),extreme(effect.argmin()),extreme(effect.argmax())]:
        variants=[]
        for m in METHODS:
            k=c+'_'+m+'_'
            links=a[c+'_Direct_links' if m=='Vector' else k+'links'][t,u]
            entry=dict(pred=a[k+'sample'][t,u].T.tolist(),links=links.tolist())
            if m in LEARN:
                current=a[k+'matrix'][t,u]
                prior=a[k+'matrix'][t-1,u] if t else (np.eye(3) if m=='Repair' else a[m+'_matrix'][-1,u])
                ev=a[k+'evidence'][t,u]
                entry.update(before=prior.tolist(),after=current.tolist(),evidence=ev.tolist())
                if m!='Sign':
                    flipped=np.linalg.norm(prior-current)>1e-10
                    assert flipped==bool(2*ev[:,1].sum()<ev[:,0].sum())
            variants.append(entry)
        rows.append(dict(t=t+S,u=u,variants=variants,truth=truth[t,u].tolist(),
                    target=[x[t,u,:,q+7].tolist() for q in Q],inputs=[x[t,:,:,q:q+4].tolist() for q in Q]))
    return rows


if __name__=='__main__':
    out={}
    for case in CASES:
        out[case]={}
        for s in SEEDS:
            a=load(s,case)
            out[case][s]={c:examples(a,c) for c in CONDITIONS}
    (BASE/'examples.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
