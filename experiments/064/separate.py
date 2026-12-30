import sys
from score import *
from pm8.hold import gate,trace,write
EXTRA=['Values','Events','Both']
def dest(s,k,n):return BASE/'extra'/name(s,k,n).name
def inverse(seed,n):
    return np.linalg.qr(np.random.default_rng([seed,n,64]).normal(size=(n,n)))[0][:2]
def diagnostic(n,seeds=SEEDS):
    ids=[(s,k) for s in seeds for k in range(2)]
    records=[world(s,k,n) for s,k in ids]
    init=np.stack([a['init'] for a in records])
    init[:,1,:,-2:]=np.eye(2)
    count=len(ids)
    x,y,fast,slow=[np.stack([r[key] for r in records],1) for key in ['x','y','f','s']]
    value=(x[:,:,1:].swapaxes(0,1)@np.stack([inverse(s,n).T for s,k in ids])).swapaxes(0,1)
    w=np.zeros((2,count,n+1));w[:,:,0]=-1
    e=np.zeros((2,count,2,n+1));j=np.zeros_like(e[0])
    l=np.zeros((2,count,n+3));q=np.zeros_like(l[0])
    h=np.zeros((3,2,count,2))
    pred=np.zeros((D,count,3,2),'f')
    gates=np.zeros((D,count,2),'f')
    u=np.zeros((count,n+3))
    for t in range(D):
        hval,hevt,hboth=h
        u[:,:-2]=x[t]
        u[:,-2:]=0
        v=value[t]
        for i,z in enumerate((fast[t],slow[t])):
            g=gate(w[i],x[t])
            gates[t,:,i]=g
            e[i]=trace(e[i],hval[i],v,g,x[t])
            hval[i]=write(hval[i],v,g)
            v=hval[i]
            l[i,z]=u[z]
            hevt[i,z]=np.einsum('mdp,mp->md',init[:,i],u)[z]
            u[:,-2:]=hevt[i]
            hboth[i,z]=(value[t] if i==0 else hboth[0])[z]
        pred[t]=h[:,1].swapaxes(0,1)
        j=write(j,e[0],g[:,None])
        r=np.clip(y[t]-hval[1],-3,3)
        for i,b in enumerate((j,e[1])):
            w[i]+=.075*np.sqrt(8/n)*np.einsum('mdp,md->mp',b,r)
        np.clip(w,-10,10,out=w)
        q[z]=l[0,z]
        r=y[t]-hevt[1]
        lower=np.einsum('mdk,md->mk',init[:,1,:,-2:],r)
        for i,err,b in [(0,lower,q),(1,r,l[1])]:
            init[:,i]+=(.2/n)*np.clip(err,-3,3)[...,None]*b[:,None]
        np.clip(init,-3,3,out=init)
    for i,(s,k) in enumerate(ids):
        yield (s,k,n),dict(pred=pred[:,i],g=gates[:,i])
def summarize():
    result={}
    for n in WIDTHS:
        for k,c in enumerate(DOM):
            a=[]
            for s in SEEDS:
                main=load(s,k,n)
                with np.load(dest(s,k,n)) as r:
                    p=np.concatenate((r['pred'],main['pred'][:,[0,9]]),1)
                a.append((((p-main['y'][:,None])**2).mean(2),main['s'],main['f']))
            q=result[c+str(n)]={}
            for key in [*WIN,'Delayed','Hold']:
                def mask(z,f):
                    if key=='Delayed':return z&~f
                    if key=='Hold':return ~z
                    return slice(*WIN[key])
                val=np.stack([v[mask(z,f)].mean(0) for v,z,f in a])
                q[key]=dict(raw=val.tolist(),mean=val.mean(0).tolist(),
                    diff={m+'-'+v:stat(val[:,i+3]-val[:,j]) for j,v in enumerate(EXTRA) for i,m in enumerate(['Stack','Repeat'])})
                if key in ['Life','Initial','Middle','Return','Delayed']:
                    print(n,c,key,*np.round(val.mean(0),4),'wins v copy',*(val[:,:3]<val[:,4:5]).sum(0))
    (BASE/'extra.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':
    if len(sys.argv)>1:
        for addr,row in diagnostic(int(sys.argv[1])):np.savez_compressed(dest(*addr),**row)
    else:summarize()
