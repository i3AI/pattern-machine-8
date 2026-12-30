"""Count fresh observations and measure message age at each population step."""
from score import *
def age(i):
    y=load(i)['marks'];s=y.shape[1]
    ticks=np.flatnonzero(np.diff(np.r_[0,np.cumsum((y>0).sum(1))//s]))
    last=np.stack([np.searchsorted(np.flatnonzero(col),ticks,side='right') for col in y.T],1)
    emitted=np.stack([np.r_[-1,np.flatnonzero(col)][pos] for col,pos in zip(y.T,last.T)],1)
    old=last==np.vstack((np.zeros(s),last[:-1]))
    ages=ticks[:,None]-emitted
    rows=[]
    for v in [12,13]:
        end=cut(i)[v+1];sl=(ticks>=end-65536)&(ticks<end)
        ix=np.repeat(long(i,v-12),2)
        for m in [~ix,ix]:
            a=ages[sl][:,m]
            rows.append([old[sl][:,m].mean(),a.mean(),np.median(a),(a>=(97 if np.array_equal(m,ix) else 17)).mean()])
    return np.array(rows).reshape(2,2,4).mean(0)
def main():
    z={};ids=np.random.default_rng(937).integers(12,size=(20000,12))
    for j,n in enumerate(WIDTHS):
        a=np.stack([age(i) for i in range(j,36,3)])
        z[n]=dict(values=a.tolist(),mean=a.mean(0).tolist(),bounds=np.percentile(a[ids].mean(1),[2.5,97.5],axis=0).tolist())
        print(n,np.round(a.mean(0),4))
    (BASE/'age.json').write_text(json.dumps(z)+'\n')
if __name__=='__main__':main()
