"""Verify registered windows and resampling against independently reconstructed lives."""
from score import *
eq=np.testing.assert_allclose
def sign_check(r,a):
    t=np.arange(END)
    panel=r['state'][0,:END]@r['mix'][:3]+r['extra'][:END]@r['mix'][3:]
    # Error of a negative sign minus positive reduces to a single cross term.
    for start in range(0,END,64):
        idx=t[t+8<=start][-128:]
        est=panel[idx]@r['projection'][0,start//64]
        g=r['goal'][idx]
        prefer_negative=(est*g*(r['cost'][0,idx]-est**2-g**2)).sum()>0
        assert np.all(a['flip'][start:start+64]==prefer_negative)
    pick=r['choice'][0,t];other=a['other']
    h=r['horizon'][0,t];j=t+h
    delta=r['reward'][t,other]-r['reward'][t,pick]
    shift=delta*r['ctx'][t]
    y=r['state'][0]
    d0=np.zeros(END);d1=d0.copy()
    for dt in range(1,9):
        add=shift*(r['delay'][t]==dt);u=t+dt-1
        base=y[u+1,0]-r['noise'][u,0]
        effect=.84*d0+.3*add
        sel=r['tone'][u]
        effect[sel]=1.8*np.tanh(np.arctanh(base[sel]/1.8)+(.92*d0[sel]+.34*add[sel])/1.8)-base[sel]
        d0=np.where(h>=dt,effect,d0);d1=np.where(h>=dt,.68*d1-.38*add,d1)
    actual=y[j,r['need'][j]]
    alt=actual+np.where(r['need'][j]==1,d1,d0)
    eq(alt,a['alt'],atol=1e-9)
    eq(delta-2*(alt-actual)*(alt+actual-2*r['goal'][t]),a['gain'],atol=1e-9)
    assert (pick[~a['flip']]==other[~a['flip']]).all()
def check():
    draws=np.random.default_rng(887).choice(12,(20000,12))
    def interval(v):
        return [v.mean(),*np.percentile(v[draws].mean(1),[2.5,97.5]),int((v>0).sum()),np.median(v),v.min(),int(88700+v.argmin())]
    Z=json.loads((BASE/'summary.json').read_text())
    D={}
    for key,(k,d) in cases.items():
        data=[];D[key]={}
        for s in SEEDS:
            file=path(s,k,d).name
            data.append(json.loads((BASE/'scores'/file.replace('.npz','.json')).read_text()))
            with np.load(BASE/'sign'/file) as a:sign_check(read(s,k,d),a)
        for w,z in Z[key].items():
            for field,ref in z['raw'].items():
                a=np.stack([x[0][w][field] for x in data])
                eq(a,ref,atol=1e-10);eq(a.mean(0),z['means'][field],atol=1e-10)
            for field in ['utility','payoff','deviation']:
                v=np.array(z['raw'][field])
                for i,j in pairs:eq(interval((v[:,i]-v[:,j])*(-1 if field=='deviation' else 1)),z[field][NAMES[i]+NAMES[j]],atol=1e-10)
            for i,n in enumerate(NAMES):eq(interval(np.array(z['raw']['align'])[:,i]),z['align'][n])
            for field in ['mute','uniform']:
                if field in z:eq(interval(np.array(z['raw'][field])),z[field])
        for w in data[0][1]:
            D[key][w]={field:interval(np.array([row[1][w][field] for row in data])) for field in data[0][1][w]}
        print('checked',key)
        for w in ['Active','LateB','Both']:
            y=D[key][w];print(w,*[round(a[0],3) for a in y.values()],np.round(y['gain'][1:3],3))
    (BASE/'diagnosis.json').write_text(json.dumps(D,allow_nan=False))
if __name__=='__main__':check()
