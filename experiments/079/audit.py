"""Check the original source and reconstruct attached decisions with alternate algebra."""
from run import *
# Bind the original audit's script-local imports to its own runner.
current=sys.modules['run']
try:
    sys.modules['run']=prior
    original=importlib.import_module('experiments.078.audit')
finally:sys.modules['run']=current
eq=original.eq

def check_source(s,k,d,r):
    original.read=lambda *args:dict(r)
    z,q,a=original.evidence(s,k,d)
    _,q0,t=prior.prepare(s,k,d)
    eq(q,q0);eq(q[2048:],r['query'])
    for key,x in t.items():eq(x,r[key])
    computed=source(a,q0,t)
    for key in computed[0]:
        x=np.stack([m[key] for m in computed])
        if key in ('slow','fast'):
            eq(np.frombuffer(hashlib.sha256(x.tobytes()).digest(),np.uint8),r['hash_'+key])
            eq(x[:,:,0],r['src_'+key])
        else:eq(x,r['src_'+key])
        z[key]=x
    for v in range(2):original.learning(z,q,a,v)
    return q[2048:]

def unit(x):return x/np.sqrt((x*x).sum(-1,keepdims=True))

def check_inputs(s,k,q,r):
    f=k*3//4
    rng=np.random.default_rng([s,k,79])
    table=rng.standard_normal((f,4));table-=table.sum(0)/f
    eq(table,r['table'])
    alt=rng.integers(f,size=len(r['ends']))[r['obj'][2048:]]
    eps=.15*rng.standard_normal((N,4))
    u=unit(rng.standard_normal((N,6,4)));eq(u,r['options'])
    mask=np.zeros(N,bool)
    for b in range(64):mask[64*b+rng.choice(64,8,replace=False)]=True
    eq(mask,r['feedback']);assert mask.sum()==512
    proj=np.linalg.qr(rng.standard_normal((36,8)))[0];eq(proj,r['projection'])
    eq(proj.T@proj,np.eye(8))
    w=r['src_slow']
    live=np.stack([np.einsum('ti,tij->tj',q,np.repeat(a[32:],64,axis=0)) for a in w])
    msg=unit(np.stack([live[0],q@w[0,32],live[1],q@proj]))
    eq(msg,r['message'])
    for v in range(2):
        h=np.arange(N)//512
        group=np.where((h==3)|(h==4)|bool(v),alt,r['family'][2048:])
        eq(group,r['group'][v])
        targets=table[group]+eps;eq(targets,r['target'][v])
        eq(np.einsum('taj,tj->ta',u,targets),r['outcomes'][v])

def check_policy(r,k,v):
    xs=[*r['message'],r['query'],r['query'],np.empty((N,0)),np.eye(k*3//4)[r['group'][v]]]
    pay=r['outcomes'][v];opts=r['options']
    offset=0
    for i,x in enumerate(xs+[xs[0]]):
        x=np.column_stack((np.ones(N),x));n=x.shape[1]*4
        weight=r['coeff'][v,:,offset:offset+n] if i<8 else np.broadcast_to(r['coeff'][v,24,:n],(64,n))
        offset+=n
        teach=r['choice'][v,:,0 if i==5 else i]
        if i<8:
            action=opts[np.arange(N),teach]
            features=np.einsum('ti,tj->tij',x,action).reshape(64,B,n)
            facts=pay[np.arange(N),teach].reshape(64,B)
            mask=r['feedback'].reshape(64,B)
            g=np.zeros((n,n));y=np.zeros(n)
            for b,w in enumerate(weight):
                eq(w+g@w,y)
                inputs=features[b,mask[b]]
                g=.98*g+inputs.T@inputs;y=.98*y+inputs.T@facts[b,mask[b]]
        response=np.einsum('bti,bij->btj',x.reshape(64,B,-1),weight.reshape(64,-1,4)).reshape(N,4)
        if i==8:response[:1536]=0
        pred=np.einsum('taj,tj->ta',opts,response)
        j=pred.argmax(1)
        eq(j,r['choice'][v,:,i]);eq(pred.max(1),r['prediction'][v,:,i]);eq(pay[np.arange(N),j],r['reward'][v,:,i])
    assert offset-n==r['coeff'].shape[-1]

def audit(s,k,d):
    r=read(s,k,d);q=check_source(s,k,d,r);check_inputs(s,k,q,r)
    for v in range(2):check_policy(r,k,v)
    print('verified',s,k,d,flush=True)
if __name__=='__main__':audit(*job(int(sys.argv[1])))
