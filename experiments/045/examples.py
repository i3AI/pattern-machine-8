import json
from run import *


def extract(a,condition):
    cfg=settings(int(a['seed']))
    j=CONDITIONS.index(condition)
    truth=a['truth'][S:] if j%2 else np.ones_like(a['truth'][S:])
    v=(a['world'] if j>=2 else a['raw'][S:])*truth[:,:,None]
    mask=cfg['mask']
    def key(m):return condition+'_'+m+'_'
    y=v[:,:,64].astype(float)
    diff=lambda m:(a[key(m)+'sample'][:,:,1]-y)**2
    advantage=diff('Direct')-diff('Shared')
    def extreme(index):return tuple(map(int,np.unravel_index(index,advantage.shape)))
    wrong=a[key('Shared')+'sign'][0]!=truth[0]
    i=int(np.flatnonzero(mask)[0])
    k=int(np.flatnonzero(~mask)[0])
    rows=[]
    for b,u in [(0,i),(0,k),(3,i),(15,i),(16,i),(31,i),extreme(advantage.argmin()),extreme(advantage.argmax())]:
        variants=[]
        for m in METHODS:
            pre=key(m)
            sg=a[pre+'sign']
            prv=a[m+'_sign'][-1] if b==0 else sg[b-1]
            before=int(truth[b,u] if m=='Informed' else prv[u])
            post=int(sg[b,u])
            source=int(cfg['donor'][S+b,u]) if m=='Shuffle' else u
            recv=a[pre+'incoming'][b,source]
            self_e=a[pre+'personal'][b,u]
            votes={'Own':self_e,'Remote':recv}.get(m,self_e+recv)
            flip=bool(2*votes[1]<votes[0])
            if m not in ('Direct','Informed'):assert post==before*(-1 if flip else 1)
            ids=a[pre+'links'][b,u]
            variants.append(dict(before=before,after=post,source=source,count=int((a[pre+'links'][b]==source).sum()),
                personal=self_e.tolist(),incoming=recv.tolist(),links=ids.tolist(),pred=a[pre+'sample'][b,u,:2].tolist(),
                inputs=[v[b,ids,q:q+4].tolist() for q in Q]))
        rows.append(dict(t=b+S,u=u,affected=bool(mask[u]),truth=int(truth[b,u]),variants=variants,
            private=a[key('Direct')+'sample'][b,u,2:].tolist(),x=[v[b,u,q:q+4].tolist() for q in Q],
            target=[float(v[b,u,q+7]) for q in Q]))
    return rows


if __name__=='__main__':
    out={}
    for c in CASES:
        out[c]={}
        for s in SEEDS:
            a=load(s,c)
            out[c][s]={k:extract(a,k) for k in CONDITIONS}
    (BASE/'examples.json').write_text(json.dumps(out,allow_nan=False,separators=(',',':')))
