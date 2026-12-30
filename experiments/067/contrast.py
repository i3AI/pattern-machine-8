from score import *
from extra import get
EXTRA=['Half','Shift']
if __name__=='__main__':
    z=json.loads((BASE/'summary.json').read_text())
    out={}
    for d,c in JOBS:
        k=c+str(d);r=z[k];tab=out[k]={}
        loss=np.stack([get(s,d,c)['loss'][G:] for s in SEEDS])
        gap=~np.stack([draw(s,d)['mask'][G:N].all(1) for s in SEEDS])
        for key,x in [('ControlGapCost',loss[gap][:,:,0].reshape(16,-1,2).mean(1)),
                      ('ControlGapOwn',loss[gap][:,:,1].reshape(16,-1,2).mean(1)),
                      ('ControlCost',loss[:,:,:,0].mean(1))]:
            blend=np.array(r[key]['raw'])[:,1]
            tab[key]=dict(raw=x.tolist(),stats={m:stat(x[:,i]) for i,m in enumerate(EXTRA)},
                          diff={m+'-Blend':stat(x[:,i]-blend) for i,m in enumerate(EXTRA)})
            print(k,key,*[np.round(a[:4],5).tolist() for a in tab[key]['diff'].values()])
        for key in ('ControlGapCost','ControlCost','ControlGapOwn'):
            print(k,key,'Current-Blend',np.round(r[key]['diff']['Current-Blend'][:4],5))
    (BASE/'extra.json').write_text(json.dumps(out,allow_nan=False))
