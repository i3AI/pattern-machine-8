from score import *
SELECT=['Loop','Lean','Add','Given','Old','Isolated']
def trace(s,n,d):
    r=read(s,n,d);y=inputs(r,d)[0]
    sign=np.unpackbits(r['bits'][1,[0,7,5,8,10]],axis=-1)[:,:,2*L:]
    ref=np.unpackbits(r['isolated'][1],axis=-1)[None,:,L:]
    sign=np.concatenate([sign,ref],axis=0)
    cost=np.maximum(np.where(sign[:,:,:-1],-y[:,2*L+1:],y[:,2*L+1:]),0)
    return np.stack([cost[:,:,j:j+64].mean((1,2)) for j in range(0,L,64)])
if __name__=='__main__':
    result={}
    z=json.loads((BASE/'summary.json').read_text())
    for key,(n,d) in cases.items():
        raw=np.stack([trace(s,n,d) for s in SEEDS])
        a=np.array(z[key]['Life']['raw']['regret'])[:,1]
        stats={m+q:[stat(raw[:,j,t]-raw[:,j,i]) for j in range(64)] for i,m in enumerate(SELECT[:4]) for t,q in enumerate(SELECT[4:],4)}
        result[key]=dict(raw=raw.tolist(),means=raw.mean(0).tolist(),pairs=stats,AddLean=stat(a[:,7]-a[:,5]))
        print(key,'AddLean',np.round(result[key]['AddLean'][:3],6))
        print(np.round(raw.mean(0)[[0,1,2,3,7,15,31,63]],4))
    (BASE/'diagnosis.json').write_text(json.dumps(result,allow_nan=False))
