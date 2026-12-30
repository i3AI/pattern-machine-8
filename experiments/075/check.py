from score import *
checks={'known':(['Life','Change'],['regretKnownBlind']),
        'varying':(['ChangeVarying'],['regretWorkBlind']),
        'repeated':(['ChangeRepeated'],['regretWorkBlind']),
        'directed':(['Life','ChangeRepeated'],['lossSpareWork','lossSpareNoise','lossSpareForeign']),
        'priority':(['Life','Change'],['regretSpareRandom']),
        'switch':(['Life','Change'],['lossSwitchWork','lossSwitchNoise']),
        'early':(['EarlyChange','EarlyReturn'],['regretSwitchBlind']),
        'old':(['Change','Return'],['regretOldBlind']),
        'priced':(['Life'],['pricedSwitchWork','pricedSwitchNoise','pricedSwitchSpare'])}
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)
def check():
    z=json.loads((BASE/'summary.json').read_text())
    ids=np.random.default_rng(875).choice(16,(20000,16))
    q=np.stack([(ids==i).mean(1) for i in range(16)],1)
    for key,sections in z.items():
        d=int(key.startswith('Tone'));n=int(key[-2:])
        for j,s in enumerate(SEEDS):
            a=draw(s,n,d);r=read(s,n,d)
            i=np.arange(3072);h=a['repeat']
            w=[i,i[:1024],i[1024:2048],i[2048:],i[1024:1152],i[2048:2176]]
            for f in (h,~h):w.extend([i[64:][f[64:]],i[1024:2048][f[1024:2048]]])
            best=(a['commands']@a['y'][:,:,None])[:,:,0].max(1)
            for (name,tab),idx in zip(sections.items(),w,strict=True):
                info=idx[a['signal'][idx]]
                r0=best[idx].mean()-r['reward'][idx].mean(0)
                loss=r0+r['work'][idx].mean(0)[ROUTE]
                win=r['win'][info];ok=win==a['requested'][info,None]
                vals=[len(idx),len(info),r0,loss,loss+.0001*r['energy'][idx].mean(0)[ROUTE],
                      r['work'][idx].mean(0),r['energy'][idx].mean(0),ok.mean(0)*100,
                      ((win!=-1)&~ok).mean(0)*100,np.square(r['reward'][idx]-r['pred'][idx]).mean(0)]
                for v,raw in zip(vals,tab['raw'].values(),strict=True):eq(v,raw[j])
        for name,tab in sections.items():
            raw={k:np.asarray(v) for k,v in tab['raw'].items()}
            for k,v in raw.items():eq(v.mean(0),tab['means'][k])
            for k,v in tab['pairs'].items():
                if k in ('priceSpare','priceSwitch'):
                    m=NAMES.index(k[5:]);x=(raw['loss'][:,0]-raw['loss'][:,m])/(raw['energy'][:,m]-raw['energy'][:,0])
                else:
                    col=next(p for p in ['regret','loss','priced'] if k.startswith(p))
                    i,j=next((i,j) for i,u in enumerate(NAMES) for j,y in enumerate(NAMES) if col+u+y==k)
                    x=raw[col][:,j]-raw[col][:,i]
                eq([x.mean(),*np.quantile(q@x,[.025,.975]),sum(x>0),np.median(x),min(x),87500+x.argmin()],v)
        print(key,{k:all(sections[t]['pairs'][p][1]>0 for t in group for p in pairs) for k,(group,pairs) in checks.items()})
if __name__=='__main__':check()
