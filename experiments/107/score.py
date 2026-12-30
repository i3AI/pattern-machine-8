from run import *
import json
draws=np.random.default_rng(917).integers(12,size=(20000,12))
def stat(a):
    v=np.asarray(a)
    assert v.shape==(12,) and np.isfinite(v).all()
    lo,hi=np.percentile(v[draws].mean(1),[2.5,97.5])
    return dict(mean=v.mean(),lo=lo,hi=hi,wins=int(sum(v>0)),median=np.median(v),worst=v.min(),seed=int(v.argmin()),values=v.tolist())
def actions(a):
    # [visit, layout, model, origin, section]
    x,y,c,z,p=[a['label'][...,k][:,None,None] for k in range(5)]
    l,r=np.moveaxis(a['slopes'],-1,0)
    addr=.5+.5*np.sign(abs(l)-abs(r))*c
    return .5+.5*addr*np.sign(np.where(c>0,l,r))*z*np.where(c>0,x,y),addr
def detail(a):
    n=a['stream'].shape[-1]
    live={}
    for t,l,h in zip(['First','Text','Long','Ink','Return'],CUT[:-1],CUT[1:]):
        for g,ix in [('all',slice(None)),('listener',slice(0,None,16)),('short',slice(6,None,16))]:
            for k in ('liveLoss','liveWrong'):
                live[t+' '+g+' '+k]=a[k][:,l:h,ix].mean(2).sum(1)/((h-l)*64-1)
    action,addr=actions(a)
    actual=np.stack([a['stream'][:,1:,::16],a['stream'][:,1:,6::16]],axis=-1)[:,None,None]
    err=a['pred']-actual
    miss=(a['pred']>=0)!=(actual>=0)
    tab={}
    for part,l,h in [('entry',0,64),('later',64,2048),('all',0,2048)]:
        take=slice(l,h);act=slice(l//16,h//16)
        errors=(err[:,:,:,take]**2).mean((3,4))
        signs=miss[:,:,:,take].mean((3,4))
        v=dict(mse=errors[...,0],short=errors[...,1],sign=signs[...,0],shortSign=signs[...,1],
           population=a['loss'][:,:,:,l//64:h//64].sum(-1)/(n*(h-l)),
           popSign=a['wrong'][:,:,:,l//64:h//64].sum(-1)/(n*(h-l)),
           action=action[:,:,:,act].mean((3,4)),address=addr[:,:,:,act].mean((3,4)))
        for t,ix in [('First',[0]),('Long',[1]),('Return',[2]),('Four',[0,2])]:
            for g,layout in enumerate(['Near','Far']):
                y={key:vals[ix,g,:].mean(0) for key,vals in v.items()}
                y.update(saving=y['mse']-y['mse'][4],skill=y['mse'][7]-y['mse'],excess=y['action']-.7,
                        control=y['action'][4]-y['action'],paired=y['mse']-y['mse'][6],shortSaving=y['short']-y['short'][4])
                tab[f'{t} {part} {layout}']=y
    return live,tab
def sections(records):
    live,tab=zip(*records)
    z={k:np.stack([u[k] for u in live]) for k in live[0]}
    return z,{k:{v:np.stack([u[k][v] for u in tab]) for v in tab[0][k]} for k in tab[0]}
def summarize(fields):
    return {k:[stat(a) for a in v.T] for k,v in fields.items()}
def package(data):
    return {k:summarize(v) for k,v in data.items()}
def main():
    result={};tables=[]
    for j,n in enumerate([16,80]):
        histories=[];rotation=[];repro=[];spec=[]
        for i in range(j,24,2):
            a=load(i);histories.append(detail(a));rotation.append(a['rotation']);repro.append(a['repro']);spec.append(a['spec'])
        z,t=sections(histories);tables.append(t)
        r=np.stack(rotation);s=np.stack(spec)
        result[str(n)]=dict(live=summarize(z),scores=package(t),validation=dict(
           repro=np.max(repro,axis=(0,1)).tolist(),
           residual=r[...,4].max((0,1,3)).tolist(),
           condition=(r[...,0]/r[...,3]).max((0,1,3)).tolist(),
           independent=(s[...,0]/s[...,3]).max((0,1,3)).tolist(),
           deficient=(s[...,3]<=np.finfo(float).eps*4*s[...,0]).sum((0,1,3)).tolist()))
    result['growth']=package({k:{v:tables[1][k][v]-arr for v,arr in fields.items()} for k,fields in tables[0].items() if k.startswith('Four later')})
    (BASE/'summary.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    for n in ('16','80','growth'):
        print(n,*NAMES)
        for layout in ('Near','Far'):
            z=(result[n] if n=='growth' else result[n]['scores'])['Four later '+layout]
            for k in ['mse','action','short','address']:
                print(layout,k,*[round(v['mean'],4) for v in z[k]])
            print('Relay vs others',[(round(v['lo'],3),round(v['hi'],3),v['wins']) for v in z['saving']])
            print('action',[(round(v['lo'],3),round(v['hi'],3)) for v in z['action']])
if __name__=='__main__':main()
