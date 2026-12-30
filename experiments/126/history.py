from score import *
def split(i):
    a=load(i);t=cut(i)//32;L=a['kind'].shape[1]
    reg,(active,vis,when,loc,fmt)=lineage(a,t)
    trained=np.zeros((2*L,L),bool)
    counts=np.zeros((4,2));D=np.arange(L)
    for j in range(4):
        lane=D//4*4+(D-j)%4
        kind=a['kind'][j]
        assert np.array_equal(kind,a['kind'][0,lane])
        for b in range(t[2*j],t[2*j+1]):
            sw=a['strength'][0,b,:L].astype(bool)
            if j and b<t[2*j+1]-2:
                take=sw&(when[b]>=0)&(when[b]<t[2*j])&(loc[b]!=D)&(fmt[b]<3)&((fmt[b]==2)==(kind==2))
                seen=trained[vis[b],lane]
                val=(a['alternate'][b+1,:L]-a['trial'][b+1,:L,0])/128
                for k,mask in enumerate([seen,~seen,~seen&(kind<2),~seen&(kind==2)]):
                    counts[k]+=[sum(take&mask),val[take&mask].sum()]
            trained[np.where(sw,vis[b],active[b]),lane]=True
    counts/=3*62*L
    np.testing.assert_allclose(counts[0]+counts[1],[reg[k][4] for k in ('promote','saving')],atol=1e-12)
    np.testing.assert_allclose(counts[2]+counts[3],counts[1],atol=1e-12)
    return counts
def main():
    out={}
    for j,n in enumerate(WIDTHS):
        a=np.array([split(i) for i in range(j,36,3)])
        out[n]={}
        for name,q in zip(['Seen','Unseen','Unseen bits','Unseen ink'],a.transpose(1,2,0)):
            out[n][name]=[stat(v) for v in q]
            print(n,name,*['%.7f [%.7f,%.7f]'%(p['mean'],p['lo'],p['hi']) for p in out[n][name]],flush=True)
    (BASE/'history.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
