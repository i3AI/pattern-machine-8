"""Two privileged probes on the same fixed behavior. Only the evaluation sees labels."""
from score import *
from pm8.contact import fit
def probe(s,k,d):
    a,q,r=old.prepare(s,k,d)
    truth,x,y,e,j=sensing(s,k,a,r)
    v=simulate(q,a['cue'],r['mem'],r['sim'],a['opts'],y,x[0],truth[0],e,j)
    raw=read(s,k,d)
    for key in ['choice','pred','port']:np.testing.assert_array_equal(v[key],raw[key][0])
    z=np.eye(k*3//4)[r['family']]
    family=np.zeros((4,z.shape[1]+1,z.shape[1]+1));full=np.zeros((37,4));g=np.zeros((37,37))
    bids=[];history=[]
    for b,row in enumerate(v['weights']):
        sl=slice(B*b,B*(b+1));t=np.arange(N)[sl]
        current=q[sl]@row[1764:1908].reshape(4,36).T
        familyhat=z[sl]@fit(family).T
        w=np.linalg.solve(g+np.eye(37),full)
        probe=q[sl]@w[:36]
        constant=np.broadcast_to(w[36],probe.shape)
        bids.append(np.stack([current,familyhat,probe,constant]))
        port=v['port'][0,sl];choice=v['choice'][0,sl]
        obs=(x[0,t,port]*a['opts'][t,choice]).sum(1)
        residual=y[t,choice]-v['pred'][0,sl]+row[5]*current[np.arange(B),port]*obs
        history.append(np.stack([obs,residual]))
        family*=.98
        data=np.column_stack([z[sl]*obs[:,None],residual])
        for c in range(4):
            m=data[port==c];family[c]+=m.T@m
        g*=.98;full*=.98
        g[:36,:36]+=q[sl].T@q[sl];g[36,36]+=B
        full[:36]+=q[sl].T@truth[0,sl];full[36]+=truth[0,sl].sum(0)
    np.savez_compressed(BASE/'probes'/path(s,k,d).name,bid=np.concatenate(bids,axis=1),history=np.concatenate(history,axis=1),q=q)
def summarize_probe(s,k,d):
    r=read(s,k,d)
    with np.load(BASE/'probes'/path(s,k,d).name) as v:bid=v['bid']
    port=np.where(r['explore'],r['draw'],abs(bid).argmax(-1));tr=r['truth'][0]
    assert np.array_equal(port[0],r['port'][0,0])
    hit=port==abs(tr).argmax(-1)
    signed=tr[np.arange(N),port]*bid[np.arange(4)[:,None],np.arange(N),port]>0
    err=((tr-bid)**2).mean(-1)
    return {w:np.stack([hit,signed,err])[:,:,m].mean(-1) for w,m in masks(r).items() if w in ('First','Long','Life')}
def merge():
    doc={}
    for key,(k,d) in cases.items():
        rows=[summarize_probe(s,k,d) for s in SEEDS]
        doc[key]={}
        for w in rows[0]:
            raw=np.stack([v[w] for v in rows])
            doc[key][w]=dict(raw=raw.tolist(),means=raw.mean(0).tolist(),
              contrasts={n:[stat(x) for x in (raw[:,:,i]-raw[:,:,j]).T] for n,i,j in [('family',1,0),('labels',2,0),('context',2,3)]})
            if w=='First':print(key,w,np.round(raw.mean(0),4))
    (BASE/'diagnosis.json').write_text(json.dumps(doc,allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)>1:probe(*job(int(sys.argv[1])))
    else:merge()
