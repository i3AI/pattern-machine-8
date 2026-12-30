from score import *
def maps3(u,y):
    f=regress(u,y)
    mode=np.linalg.svd(f,full_matrices=False)[0][...,:2]
    return normalize(np.stack((f@regress(y,u),f@transpose(f),mode@transpose(mode)),axis=1))
def trial(s,n,d):
    a=draw(s,n,d);r=read(s,n,d)
    angles=np.random.default_rng([s,n,d,74,2]).uniform(-np.pi,np.pi,1024)
    log={}
    t=np.arange(B)
    for b in range(16,32):
        g=slice(b*B,b*B+B);sel=np.where(r['keep'][g,0])[1].reshape(B,-1)
        u,y,alt=contacts(s,n,d,b,a['requested'][g],angles[(b-16)*B:(b-15)*B])
        codes=maps3(u[t[:,None],sel],y[t[:,None],sel])
        tests=maps3(np.repeat(u[:,-1:],2,axis=1),np.stack([y[:,-1],alt],1))
        sim=(codes[:,:,None]*tests[:,:,:,None]).sum((-1,-2))
        idx=sim.argmax(3)
        win=np.where(sim.max(3)>=.65,sel[t[:,None,None],idx],-1)
        design=features(a['tag'][g],r['forecast'][g])
        x=a['x'][g][t[:,None,None],win]*(win>=0)[...,None]
        z=design[t[:,None,None],win]@r['rw'][b,0]
        pred=np.einsum('bmgi,bji->bmgj',x*z[...,None],a['commands'][g])
        choice=pred.argmax(-1)
        reward=all_options({k:a[k][g] for k in ('commands','y')})[t[:,None,None],choice]
        for key,v in dict(win=win.astype(np.int8),choice=choice.astype(np.int8),pred=pred.max(-1),reward=reward).items():
            np.testing.assert_array_equal(v[:,0,0],r[key][g,0]) if key in ('win','choice') else np.testing.assert_allclose(v[:,0,0],r[key][g,0],atol=1e-10)
            log.setdefault(key,[]).append(v)
    np.savez_compressed(BASE/'geometry'/path(s,n,d).name,**{k:np.concatenate(v) for k,v in log.items()})
def summarize_extra(s,n,d):
    a=draw(s,n,d);g=slice(1024,2048)
    pay=all_options(a)[g];oracle=pay.max(1)
    with np.load(BASE/'geometry'/path(s,n,d).name) as z:
        regret=(oracle[:,None,None]-z['reward']).mean(0)
        saving=100*(1-regret/(oracle-pay[:,0]).mean())
        hit=(a['requested'][g,None,None]==z['win'])[a['signal'][g]].mean(0)
    return saving,100*hit
if __name__=='__main__':
    if len(sys.argv)>1:
        par=job(int(sys.argv[1]));trial(*par);print(*par,flush=True)
    else:
        assert len(list((BASE/'geometry').glob('*.npz')))==64
        out={}
        for n in SIZES:
            for d,name in enumerate(DOM):
                k=name+str(n)
                data=np.stack([summarize_extra(s,n,d) for s in SEEDS])
                stat={};x=data[:,0]
                for j,m in enumerate(['Round','Gram','Project']):
                    for l,label in enumerate(['base','rot']):
                        stat[label+m]=stats(x[:,j,l])
                        if j:stat[label+'vs'+m]=stats(x[:,0,l]-x[:,j,l])
                out[k]=dict(raw=data.tolist(),stats=stat,means=data.mean(0).tolist())
                print(k,np.round(data.mean(0),2),{j:np.round(z[:3],2).tolist() for j,z in stat.items() if 'vs' in j})
        (BASE/'extra.json').write_text(json.dumps(out,allow_nan=False))
