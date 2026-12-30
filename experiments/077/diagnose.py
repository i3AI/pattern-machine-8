from score import *
def detail(r,k):
    retrieved,truth=intervals(r);t=np.arange(N)
    w=windows(r,k);w['Near']=w['Repeat']&~w['Distant']
    i=r['slots'][:,:2];e=np.r_[0,r['cuts']]
    left=e[np.maximum(i-1,0)];right=e[i]
    a,b=truth.T[:,:,None,None]
    def iou(l,h):
        return np.maximum(0,np.minimum(b,h)-np.maximum(a,l))/np.maximum(1,np.maximum(h,b)-np.minimum(l,a))
    best=iou(left,right).max(2)
    got=iou(retrieved[:,:2,0,None],retrieved[:,:2,1,None])[:,:,0]
    mid=retrieved[:,:2].sum(2)//2;source=np.searchsorted(r['ends'],mid,side='right')
    stale=(source<r['prev'][:,None])&(r['ids'][source]==r['ids'][r['cur'],None])&(r['win'][:,:2]>=0)
    x={'best':best,'got':got,'discarded':best==0,'unread':(best>0)&(got==0),'stale':stale}
    return {name:{key:v[w[name]].mean(0).tolist() for key,v in x.items()} for name in ['Repeat','Near','Updated','Distant']}
if __name__=='__main__':
    out={}
    for k in SIZES:
        for d,key in enumerate(DOM):
            raw=[detail(read(s,k,d),k) for s in SEEDS]
            means={name:{m:np.mean([a[name][m] for a in raw],0).tolist() for m in vals} for name,vals in raw[0].items()}
            out[key+str(k)]=dict(raw=raw,means=means)
            print(key,k)
            for name,v in means.items():print(name,' '.join(m+str(np.round(x,3)) for m,x in v.items()))
    (BASE/'diagnosis.json').write_text(json.dumps(out,allow_nan=False))
