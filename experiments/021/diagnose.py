"""Can an old consumer understand a new message if only its gain is adjusted?"""
import json
import numpy as np
from pm8.unit import bias,features,quant
from pm8.relevance import apply
from run import world,B,CUT,BASE,SEEDS,DOMAINS,BASELINE
from score import load,metrics


def weights(state,cue):
    mu=state[:27]
    basis=state[27:81].reshape(27,2)
    reader=state[81:].reshape(3,6)
    return bias(quant((features(cue)-mu)@basis))@reader


def check(s,t):
    a=load(s,'both',t)
    w=world(s,'both')
    segment=slice(CUT-B,CUT)
    early,late=[quant(apply(weights(a['states'][0,j,0],w['lo'][segment]),
                            w['streams'][t]['x'][segment])) for j in (5,15)]
    slope=(early*late).sum()/(late**2).sum()
    angle=(early*late).sum()/(np.linalg.norm(early)*np.linalg.norm(late))
    row=dict(seed=s,slope=slope,angle=angle)
    for d in DOMAINS:
        m=metrics(a,d)
        p=a[d+'_pred'][:,4]
        y=a[d+'_target']
        def saved(k):
            return 1-((k*p-y)**2).mean()/m['mse'][BASELINE]
        row[d]=[m['saved'][5],saved(1),saved(max(0,slope)),saved(slope),m['saved'][0]]
    return row


def summarize(t):
    rows=[check(s,t) for s in SEEDS]
    active=np.array([r[t][0]>=.30 for r in rows])
    out=dict(records=rows,established=int(active.sum()),negative=sum(int(r['slope']<0) for r in rows),
             median_gain=np.median([r['slope'] for r in rows]))
    for d in DOMAINS:
        x=np.array([a[d] for a in rows])
        out[d]=dict(full=x.mean(0).tolist(),established=x[active].mean(0).tolist(),
                    lost=int((x[active,1]<0).sum()),restored=int((x[active,2]>=.30).sum()))
    return out


if __name__=='__main__':
    result={d:summarize(d) for d in DOMAINS}
    for t,r in result.items():
        print(t,{k:v for k,v in r.items() if k!='records'})
    (BASE/'diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
