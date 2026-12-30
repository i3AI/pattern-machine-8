from score import *
def diagnose(i):
    a=load(i);out={}
    raw,_=world(i);ds,f,var=plan(i,raw)
    t=np.flatnonzero(ds)
    for j in [0,1,5]:
        x,_=common(i,j)
        y=x[65:,::16][None];p=a['listener'][:,j]
        offset=(y.mean(1)-p.mean(1))**2
        u=y-y.mean(1,keepdims=True);v=p-p.mean(1,keepdims=True)
        vy=(u*u).mean(1);vp=(v*v).mean(1);cov=(u*v).mean(1)
        scale=np.divide(cov,vp,out=np.zeros_like(cov),where=vp>0)
        best=((u-scale[:,None]*v)**2).mean(1)
        np.testing.assert_allclose(((y-p)**2).mean(1),offset+vy+vp-2*cov,atol=1e-11)
        np.testing.assert_allclose(best,vy-scale*cov,atol=1e-11)
        row=dict(offset=offset,response=vp,target=np.broadcast_to(vy,offset.shape),cov=cov,best=best,
              reverse=scale<0,centered=vy+vp-2*cov)
        if j:
            ok=t>=POINTS[j]-8192
            ok&=t<POINTS[j]
            goal0=np.repeat(f[t[ok],:,0][None],4,axis=0);goal0[1]=var[t[ok]]
            address,z=np.moveaxis(a['action'][:,ok],-1,0)
            right=address==(raw[t[ok],14::16]<0)
            hit=z*f[t[ok],:,6]==goal0
            row['conditional']=(hit&right).sum(1)/right.sum(1)
        out[VISITS[j]]={k:v.mean(1) for k,v in row.items()}
    return out
def main():
    z={}
    for j,n in enumerate(['16','80']):
        a=[diagnose(i) for i in range(j,24,2)]
        z[n]={w:{k:[stat(v) for v in np.stack([r[w][k] for r in a]).T] for k in row} for w,row in a[0].items()}
        for w,row in z[n].items():
            for k,v in row.items():print(n,w,k,*[round(x['mean'],4) for x in v])
    (BASE/'diagnosis.json').write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
