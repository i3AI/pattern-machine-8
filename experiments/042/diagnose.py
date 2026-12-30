from score import *


def diagnostic(items):
    answer={}
    for label in ['stable','late','final']:
        start,end=PHASES[label]
        ix=slice(E+start,E+end)
        v=np.stack([[a[f'384_{j}_loss'][:,ix] for j in (0,2,4)] for a in items])
        links=np.stack([a['384_4_links'][:,ix] for a in items])
        same=links[...,0]%11==links[...,1]%11
        def savings(h):
            x=h.sum((2,3))
            return 1-x[...,0]/x[...,4]
        output={}
        for name,m in [('affected',slice(0,2)),('stable',slice(2,4))]:
            s=savings(v[:,:,m])
            output[name]=[desc(s[:,0]-s[:,j]) for j in (1,2)]
        output['duplicated']=desc(same.mean((1,2)))
        def fraction(mask):
            x=v[:,2][mask].sum(0)
            return (1-x[0]/x[4]) if x[4]>0 else None
        output['pooled']=[fraction(same),fraction(~same)]
        answer[label]=output
    return answer


if __name__=='__main__':
    out={}
    for c in CASES:
        out[c]=diagnostic([load(s,c) for s in SEEDS])
        for k,r in out[c].items():
            print(c,k,[[round(a[0],4) for a in r[z]] for z in ['affected','stable']],r['duplicated'][0],r['pooled'])
    (BASE/'diagnostic.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
