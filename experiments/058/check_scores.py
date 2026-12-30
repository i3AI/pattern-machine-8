import json
from run import *
from numpy.testing import assert_allclose as check

data=json.loads((BASE/'summary.json').read_text())
idx=np.random.default_rng(858).choice(len(SEEDS),size=(20000,len(SEEDS)))
windows={'Early':slice(512),'Life':slice(None),'Late':slice(3072,D)}


def verify(x,a):
    lo,hi=np.quantile(x[idx].mean(axis=1),[.025,.975])
    check([np.mean(x),lo,hi,sum(x>0),np.median(x),min(x),85800+x.argmin()],a,atol=1e-12)


for n in WIDTHS:
    records={r:[load(s,n,r) for s in SEEDS] for r in REGIMES}
    for w,c in enumerate(CASES):
        for t,q in enumerate(TESTS):
            for met in ['forecast','cost']:
                key=data[str(n)][c+q+met]
                k=K if met=='cost' else 8
                values={}
                for r,rows in records.items():
                    arr=np.stack([row[met][w,t,:,:k] for row in rows])
                    check(np.array(key[r]['curve']).T,[np.mean(s,axis=(0,1)) for s in np.split(arr,32,axis=1)],atol=1e-12)
                    for win,sl in windows.items():
                        z=key[r][win]
                        a=values[r,win]=np.mean(arr[:,sl],axis=1)
                        check(a,z['raw'])
                        check(a.mean(0),[z['mean'][nm] for nm in NAMES[:k]])
                        for j in range(2):
                            for i in range(j+1,k):
                                verify(a[:,i]-a[:,j],z['diff'][NAMES[i]+'-'+NAMES[j]])
                for win in windows:
                    x,y=[values[r,win] for r in REGIMES]
                    for j,nm in enumerate(NAMES[:2]):
                        verify((x[:,2]-x[:,j])-(y[:,2]-y[:,j]),key[win][nm])
        for nm in ['Joint','Relay']:
            for m in ['cost','forecast']:
                item=data[str(n)][c+'Unfamiliar'+m]
                tests=['Local','Blind','Wrong','Passive']+(['Idle','Random'] if m=='cost' else [])
                failed=[k for k in tests if item['Related']['Late']['diff'][k+'-'+nm][1]<=0]
                if item['Late'][nm][1]<=0:failed.append('interaction')
                print(c,n,nm,m,'failed comparisons',failed)
                if m=='cost':
                    fam=data[str(n)][c+'Familiarcost']['Related']['Late']['diff']
                    assert all(fam[k+'-'+nm][1]>0 for k in ['Blind','Random','Idle'])
                    assert fam['Relay-Joint'][1]>0
                    assert item['Related']['Late']['diff']['Near-Relay'][1]>0
print('All saved score statistics verified')
