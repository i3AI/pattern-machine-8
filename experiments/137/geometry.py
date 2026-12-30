from score import *
def tell(i):
    s=cfg(i)[1]//4
    a=load(i)['snap']
    start=init(i)
    def frame(B,axis,sign):
        ideal=np.zeros((s,4,4,2))
        for j in range(2):ideal[:,2:,j,j]=sign/np.sqrt(2.)
        images=B[0]@ideal.reshape(s,16,2)
        worst=np.linalg.svd(images,compute_uv=False)[:,1]**2
        gram=images.swapaxes(1,2)@images
        np.testing.assert_allclose(worst,np.linalg.eigvalsh(gram)[:,0],atol=1e-11)
        pairs=(images[:,:,1,None]*images[:,None,:,0]).reshape(s,16)
        code=np.einsum('sij,sj->si',B[1],pairs)
        def frac(x,y):
            d=(y*y).sum(1)
            return (x*x).sum(1)/np.where(d>0,d,1)
        second=frac(code,pairs)
        msg=(axis*code).sum(1,keepdims=True)
        top=frac(msg,code)
        np.testing.assert_allclose(top*second,frac(msg,pairs),atol=1e-11)
        q=np.stack([worst,second,top],1)
        assert q.min()>=0 and q.max()<=1+1e-10
        return q
    z=[]
    for j in range(2):
        _,_,sign,_=layout(i,j)
        end=a[11+j]
        z.append([frame(end[:,:,:64].reshape(3,s,4,16),end[2,:,64:68],sign),
                  frame(start[:,:,4:].reshape(3,s,4,16),start[2,:,:4],sign)])
    return np.array(z)
def main():
    raw=[tell(i) for i in range(36)]
    z={}
    for j,n in enumerate(WIDTHS):
        q=np.stack(raw[j::3]).mean((1,3))
        m=np.concatenate([q,(q[:,0]-q[:,1])[:,None,:]],axis=1)
        z[n]=dict(mean=m.mean(0).tolist(),ci=np.percentile(m[draws].mean(1),[2.5,97.5],0).tolist())
        print(n,m.mean(0).round(5))
    (BASE/'geometry.json').write_text(json.dumps(dict(values=[u.tolist() for u in raw],summary=z),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
