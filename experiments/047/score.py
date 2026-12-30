from run import *
import json
PHASES={'stable':(80,96,2),'prefix':(96,97,0),'suffix':(96,97,1),'first':(96,97,2),'early':(96,100,2),
        'middle':(100,108,2),'late':(108,112,2),'mixed':(96,112,2),'return':(112,113,2),
        'restored':(112,128,2),'overall':(96,128,2)}
BOOT=np.random.default_rng(847).integers(20,size=(20000,20))
CNT=np.stack([(BOOT==j).sum(1) for j in range(20)],1).astype(float)
SPLITS=['all','affected','untouched']
PAIRS=[(k,j) for k in (2,5) for j in (0,k+1,k+2,1)]+[(2,5)]


def desc(x):
    assert x.shape[0]==20 and np.isfinite(x).all()
    low,high=np.quantile(CNT@x/20,[.025,.975],axis=0)
    return [[float(v.mean()),float(l),float(h),int((v>0).sum()),float(np.median(v)),float(v.min()),int(SEEDS[v.argmin()])] for v,l,h in zip(x.T,low,high)]


def analyze(items,mode):
    start=80 if mode=='Live' else 96
    cfg=[config(int(a['seed'])) for a in items]
    truth=np.stack([c['partner'] for c in cfg])
    mask=truth!=np.arange(N)
    def get(k):return np.stack([[a[mode+'_'+m+'_'+k] for m in METHODS[int(k=='pair'):]] for a in items])
    loss=get('loss')
    pairs=get('pair')
    correct=(pairs==truth[:,None,None,:])&mask[:,None,None,:]
    chosen=pairs!=np.arange(N)
    offers=[]
    for m in METHODS[1:]:
        o=np.stack([c[m[-2:]][start-80:] if m!='Known' else np.broadcast_to(c['known'][None,:,None],(128-start,N,1)) for c in cfg])
        offers.append(((o==truth[:,None,:,None]).any(3)&mask[:,None]).sum(2)/12)
    out={'offers':np.mean(offers,1).tolist()}
    ok=np.zeros_like(correct)
    ok[:,:,96-start:112-start]=correct[:,:,96-start:112-start]
    out['true']=(ok.sum(3)/12).mean(0).tolist()
    out['false']=((chosen&~ok).sum(3)/36).mean(0).tolist()
    for label,take in zip(SPLITS,[np.ones_like(mask),mask,~mask]):
        cost=(loss*take[:,None,None,:,None]).sum(3)
        total=cost.sum(3)
        curve=1-total/total[:,:1]
        row=out[label]=dict(curve=curve.mean(0).tolist(),phase={})
        gaps=[]
        for p,(b,e,k) in PHASES.items():
            if b<start:continue
            z=slice(b-start,e-start)
            y=(cost[:,:,z,k] if k<2 else total[:,:,z]).sum(2)
            v=1-y/y[:,:1]
            diff=np.stack([v[:,i]-v[:,j] for i,j in PAIRS],1)
            if p in ('early','late'):gaps.append(diff[:,-1])
            row['phase'][p]=dict(values=v.tolist(),summary=desc(v),diff=desc(diff))
        row['gapChange']=desc((gaps[1]-gaps[0])[:,None])[0]
    return out


def main():
    results={}
    for case in CASES:
        items=[load(s,case) for s in SEEDS]
        results[case]={}
        for mode in MODES:
            a=results[case][mode]=analyze(items,mode)
            print(case,mode)
            for p,v in a['all']['phase'].items():
                print(p,np.round(100*np.array(v['summary'])[:,0],2))
            print('paired',np.round(100*np.array(a['all']['phase']['mixed']['diff'])[:,:3],2))
            print('untouched',np.round(100*np.array(a['untouched']['phase']['mixed']['summary'])[:,0],2))
            print('true',np.round(100*np.mean(np.array(a['true'])[:,-32:-16],1),2))
            print('false',np.round(100*np.mean(np.array(a['false'])[:,-32:-16],1),2))
            print('gapChange',np.round(100*np.array(a['all']['gapChange'][:3]),2))
    (BASE/'summary.json').write_text(json.dumps(results,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':main()
