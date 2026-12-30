from pm8.unit import Unit,bias,ridge,H
from pm8.world import make,B,COUNT
from pathlib import Path
import numpy as np,sys,time,json
def mse(x,y):return float(((x-y)**2).sum(1).mean())
def run(seed,arm,variant='drift',count=COUNT,observer=None):
    x,routes,block,truth=make(seed,variant)
    cells=[Unit(arm) for i in range(3)]
    records=[];codes=[];forecasts=[]
    for j in range(count):
        sl=slice(j*B,(j+1)*B)
        inp=[];zs=[];pred=[]
        for k,cell in enumerate(cells):
            core=x[sl,[0,1] if k==0 else [3,2]].reshape(B,8) if k<2 else zs[0]
            extra=block(k,sl,x[sl,2-k] if k<2 else zs[1])
            inp.append((core,extra))
            z,y=cell.emit(core,extra)
            zs.append(z);pred.append(y)
        records.append(dict(block=j,picks=[c.pick for c in cells],gains=[c.gains for c in cells],
            correct=[float(np.mean(c.pick==r[sl])) for c,r in zip(cells,routes)]))
        codes.append(zs);forecasts.append(pred[-1])
        for k,c in enumerate(cells):
            if j>=20 and (arm in ('freeze','anchorfreeze') or (arm in ('fixedlow','anchorlow') and k<2)):continue
            c.update(*inp[k],force=routes[k][0] if variant=='forced' and k==2 else None)
    # Evaluation is disjoint from learning. The fixed consumer never recalibrates.
    z=np.concatenate(codes,axis=1)
    y=np.vstack(forecasts)
    if observer is not None:observer(z,truth)
    warm=slice(16*B,20*B)
    f=[ridge(bias(zi[warm]),ti[warm]) for zi,ti in zip(z,truth)]
    for j,r in enumerate(records):
        sl=slice(j*B,(j+1)*B)
        future=truth[2][j*B+H:(j+1)*B+H]
        r['current']=[mse(bias(zi[sl])@a,ti[sl]) for zi,a,ti in zip(z,f,truth)]
        r['future']=mse(bias(y[sl])@f[-1],future)
        test=slice(j*B+512,(j+1)*B)
        ref=ridge(bias(z[-1,sl][:512]),truth[2][sl][:512])
        r['refit']=mse(bias(y[test])@ref,future[512:])
        r['accessible']=mse(bias(z[-1,test])@ref,truth[2][test])
        r['native']=mse(y[sl][:-H],z[-1,sl][H:])/max(1e-8,z[-1,sl].var(0).sum())
        r['example']=[x[sl][800].tolist(),z[:,sl][:,800].tolist(),(bias(y[sl])@f[-1])[800].tolist(),future[800].tolist()]
    return records
if __name__=='__main__':
    folder,seed,variant,*arms=sys.argv[1:]
    for arm in arms:
        start=time.monotonic()
        out=Path('experiments/001',folder,f'{seed}_{variant}_{arm}.json')
        if out.exists():continue
        rows=run(int(seed),arm,variant)
        out.write_text(json.dumps(rows))
        print(seed,variant,arm,round(time.monotonic()-start,1),np.round([np.mean([r['future'] for r in rows[a:b]]) for a,b in [(20,24),(34,44),(62,72),(84,96)]],3),flush=True)
