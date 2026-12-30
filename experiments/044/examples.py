from score import *


def examples(a,c):
    cfg=setup(int(a['seed']))
    get=lambda k:a[c+'_'+k]
    target=a['raw'][CUT:,:,Q+7].astype(float)
    focus='Live' if c=='old' else 'Inherit'
    benefit=((get('Similar_sample')-target)**2-(get(focus+'_sample')-target)**2)[:32]
    def extreme(j):
        b,i=np.unravel_index(j,benefit.shape)
        return int(b),int(i)
    out=[]
    for b,i in [(0,0),(3,0),(15,0),(31,0),(32,0),(63,0),extreme(benefit.argmin()),extreme(benefit.argmax())]:
        u=b//2
        t=CUT+b
        start=CUT+2*u
        prev=a['raw'][start-1,:,-32:].astype(float)
        variants=[]
        for m in METHODS[c]:
            ids=get(m+'_links')[u,i]
            j=int(get(m+'_choice')[u,i])
            offers=sample(np.array([i]),ids[None,:2],cfg['ranks'][start//2,i:i+1])[0]
            assert offers[j]==ids[2]
            z=describe(prev[i:i+1],prev[offers][None])[0]
            w=get(focus+'_weights')[u,i] if c=='old' else a['transfer'][0,i]
            if m in ('Live','Fresh'):w=get(m+'_weights')[u,i]
            if m=='Across':w=a['across'][0,i]
            score=z@w
            if m in ('Live','Fresh','Inherit','Across'):assert score.max()-score[j]<1e-10
            if m=='Similar':assert z[:,9:].max(1).argmax()==j
            variants.append(dict(links=ids.tolist(),x=a['raw'][t,ids,Q:Q+4].tolist(),
                pred=float(get(m+'_sample')[b,i]),choice=j,offers=offers.tolist(),
                lag=z[:,:9].tolist(),score=score.tolist() if m in ('Live','Fresh','Inherit','Across') else None,
                gain=float(get(m+'_gain')[2*u+1,i,2]),same=(a['mapping'][start,offers]//12==a['mapping'][start,i]//12).tolist()))
        out.append(dict(t=t,i=i,x=a['raw'][t,i,Q:Q+4].tolist(),y=float(target[b,i]),local=float(get('local')[b,i]),
                        variants=variants))
    return out


if __name__=='__main__':
    records={}
    for case in CASES:
        records[case]={}
        for s in SEEDS:
            a=load(s,case)
            records[case][s]={c:examples(a,c) for c in METHODS}
    (BASE/'examples.json').write_text(json.dumps(records,allow_nan=False,separators=(',',':')))
