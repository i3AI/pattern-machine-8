from score import *
def trace(r,a,p):
    ticks,sites=np.nonzero(windows(r,a)['New' if a else 'Early'])
    interval=np.searchsorted(r['edges'],ticks,side='right')-1
    delay=ticks-r['edges'][interval]
    index=(sites[:,None]+np.arange(-1,2))%r['x'].shape[1]
    chosen=r['pick'][ticks[:,None]//4,0,index]
    assert (chosen>=0).all()
    multiple=np.ptp(chosen,axis=1)>0
    seq=np.repeat(r['modes'],np.diff(r['edges']),0)
    bank=seq[:len(r['bank'])*64].reshape(-1,64,len(r['perm']))
    truth=seq[ticks[:,None],index]
    matched=((bank.min(1)[chosen,index]==truth)&(bank.max(1)[chosen,index]==truth)).all(1)
    sq=(p[1][:,ticks,sites]-r['x'][ticks+2,sites])**2
    vals=np.vstack([sq,multiple,matched])
    return np.stack([vals[:,delay//4==j].mean(1) for j in range(8)])
def extract(j):
    args=job(j)
    r=read(*args)
    np.save(BASE/'traces'/file(*args).with_suffix('.npy').name,trace(r,args[-1],play(r,args[2])))
def collect_traces():
    out={}
    for c in CASES:
        raw=np.stack([np.load(BASE/'traces'/file(s,*c).with_suffix('.npy').name) for s in SEEDS])
        out[key(*c)]=dict(raw=raw.tolist(),mean=raw.mean(0).tolist())
        print(key(*c),np.round(raw.mean(0)[[0,3,7]][:,[0,1,4,10,11]],3))
    (BASE/'diagnosis.json').write_text(json.dumps(out,allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)>1:extract(int(sys.argv[1]))
    else:collect_traces()
