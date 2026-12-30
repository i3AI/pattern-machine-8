from score import *
import copy
def replay(i):
    x,kind,template,coin=world(i);n=x.shape[1];h=n//2;t=cut(i)
    c=Agent(i,0);out=[]
    a=load(i)
    for l in range(0,len(x),512):
        data=x[l:l+512];draw=coin[l:l+512]
        j=np.searchsorted(t[1:],l,side='right')
        late=j%2 and l>=t[j+1]-8192
        if late and n==32:prev=copy.deepcopy(c)
        r=c.step(data,draw)
        if not late:continue
        if n==32:
            for tick in [0,126,254,511]:
                d=data.copy();d[tick,:h]=-data[tick,np.arange(h)^1]
                rr=copy.deepcopy(prev).step(d,draw)
                np.testing.assert_array_equal(rr[:tick+1,:8],r[:tick+1,:8])
        p=r[:,2,:h];q=r[:,3,:h];s=np.sign(q[:,::2]-q[:,1::2])
        def saving(err):
            return .25*(s*(err[:,::2]-err[:,1::2])).mean(1)
        now=saving((p-data[:,:h])**2);expected=saving(p*p)
        # shared random magnitude contrast plus independent sign contributions
        variance=(.25*.99*(s*template[:h//2]).mean(1))**2
        variance+=.25*.505*((p.reshape(512,-1,2)**2).sum(2)*s**2).sum(1)/(h//2)**2
        out.append([now.mean(),expected.mean(),variance.sum()])
    return np.array(out).reshape(3,16,3).sum(1)/[16,16,8192**2]
def main():
    z=json.loads((BASE/'summary.json').read_text());table={}
    for s in (1,2):
        n=str(WIDTHS[s]);rows=np.stack([replay(i) for i in range(s,36,3)])
        for j,v in enumerate(VISITS[1::2]):
            a=z[n][v+' late Cue'];y,x,var=rows[:,j].T
            np.testing.assert_allclose(y,a['matched'][1]['values'],atol=1e-11)
            row=[a['advantage'][1],stat(y),stat(x),stat(y-x),np.sqrt(var.sum())/12]
            table[n+' '+v]=row
            print(n,v,*['%.6f [%.6f,%.6f]'%(p['mean'],p['lo'],p['hi']) for p in row[:-1]],row[-1],flush=True)
    (BASE/'cue.json').write_text(json.dumps(table,allow_nan=False)+'\n')
if __name__=='__main__':main()
