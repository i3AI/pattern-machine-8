from score import *
from audit import eq
def check():
    z=json.loads((BASE/'summary.json').read_text())
    ids=np.random.default_rng(876).choice(12,(20000,12))
    def verify(x,v):
        eq([x.mean(),*np.quantile(x[ids].mean(-1),[.025,.975]),sum(x>0),np.median(x),min(x),87600+x.argmin()],v)
    for key,sections in z.items():
        d=int(key.startswith('Tone'));n=int(key[-2:])
        for j,s in enumerate(SEEDS):
            r=read(s,n,d);i=np.arange(1536);t=i[512:1024];u=r['useful'][t]
            w=[i,i[:512],t,i[1024:],t[:128],i[1024:1152],t[u],t[~u]]
            lo,hi=r['truth'].T[:,:,None,None]
            x=r['left'];y=r['right']
            inter=np.clip(np.minimum(y,hi)-np.maximum(x,lo),0,None)
            overlap=inter/((y-x)+(hi-lo)-inter)
            got=(overlap*(r['win'][...,None]==np.arange(n//4))).sum(2)
            pay=r['pay'][i[:,None],r['choice']];eq(pay,r['reward'])
            for (name,tab),idx in zip(sections.items(),w,strict=True):
                info=idx[r['useful'][idx]]
                v=[len(idx),len(info),r['pay'][idx].max(1).mean()-pay[idx].mean(0),pay[idx].mean(0),
                   np.mean((r['pred'][idx]-pay[idx])**2,axis=0),np.mean(r['work'][idx]),np.mean(r['energy'][idx]),
                   r['count'][idx].mean(0),overlap[info].max(-1).mean(0) if info.size else [],got[info].mean(0) if info.size else []]
                for value,arr in zip(v,tab['raw'].values(),strict=True):eq(value,arr[j])
        for name,tab in sections.items():
            raw={k:np.asarray(v) for k,v in tab['raw'].items()}
            for k,v in raw.items():eq(v.mean(0),tab['means'][k])
            for k,v in tab['stats'].items():verify(raw['regret'][:,NAMES.index(k)],v)
            for k,v in tab['pairs'].items():
                i,j=next((i,j) for i,m in enumerate(NAMES) for j,l in enumerate(NAMES) if m+l==k)
                verify(raw['regret'][:,j]-raw['regret'][:,i],v)
        for name in ('Life','Change'):
            for k in ('GivenBlind','EffectSight','EffectEarlier','EffectClock','EffectRolling','EffectRandom'):
                assert sections[name]['pairs'][k][1]>0
        for name in ('EarlyChange','EarlyReturn'):assert sections[name]['pairs']['EffectBlind'][1]>0
        for name in ('Change','Return'):assert sections[name]['pairs']['OldBlind'][1]>0
        print(key,'all passed',np.round([sections[w]['pairs'][m][:3] for w,m in [('Change','OldBlind'),('Return','OldBlind'),('EarlyChange','EffectBlind'),('EarlyReturn','EffectBlind')]],4))
if __name__=='__main__':check()
