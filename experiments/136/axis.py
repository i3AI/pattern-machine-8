from score import *
def main():
    records=[];z={}
    for i in range(36):
        a=load(i)
        f=a['frames'].reshape(20,3,3,64)
        u=f[:,:,:2]
        q=(u[...,36]+u[...,52])**2/2
        direction=np.zeros(64);direction[[36,52]]=2**-.5
        assert np.allclose(np.square(u@direction)/(u*u).sum(-1),q)
        assert np.all((q>=0)&(q<=1+1e-9))
        # At 640 ... 1536 and 1664 ... 2560, releases 5–12 and 13–20.
        t=cut(i)//1024
        assert t[11]==520
        lead=[bool(a['regions'][t[j],0]%4==2) for j in [11,12]]
        assert sum(lead)==1
        records.append(dict(lead=lead,axis=q.tolist()))
    for j,n in enumerate(WIDTHS):
        z[n]={}
        for name,forward in [('ahead',True),('reverse',False)]:
            acc=[]
            for r in records[j::3]:
                k=r['lead'].index(forward)
                acc.append(np.array(r['axis'])[8+8*k:12+8*k].mean(0))
            acc=np.array(acc)
            z[n][name]=dict(mean=acc.mean(0).tolist(),ci=np.percentile(acc[draws].mean(1),[2.5,97.5],axis=0).tolist())
            print(n,name,acc.mean(0).round(4).ravel())
    (BASE/'axis.json').write_text(json.dumps(dict(records=records,summary=z),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
