from run import *
import json
def inspect(i):
    a=load(i);t=cut(i)//512
    num=np.zeros(5);den=num.copy();total=0
    for visit in (6,7):
        slots=np.argsort(layout(i,visit-6))
        u=slots[a['orders'][np.arange(t[visit]+128,t[visit+1])//32]]
        l,r=u[:,:,::2],u[:,:,1::2]
        same=l//4==r//4
        num+=(same&(l%2!=r%2)).sum((0,2))
        den+=same.sum((0,2));total+=len(u)*l.shape[-1]
    return np.array([num/total,den/total])
def main():
    z=json.load(open(BASE/'summary.json'));ids=np.random.default_rng(935).integers(12,size=(20000,12))
    result={}
    for m,n in enumerate(WIDTHS):
        def bounds(a):
            return [a.mean(axis=0).tolist(),*np.percentile(a[ids].mean(1),[2.5,97.5],axis=0).tolist()]
        q=np.array([inspect(i) for i in range(m,36,3)])
        p=np.array([v['values'] for v in z[str(n)]['Pooled Late']['prior']])
        ratio=q.mean(0);exchange=q[ids].mean(1)[:,:,0]
        item=dict(directed=bounds(q[:,0]),matched=q[:,1].mean(0).tolist(),
          exchange=[ratio[0,0]/ratio[1,0],*np.percentile(exchange[:,0]/exchange[:,1],[2.5,97.5]).tolist()],
          physical_over_global=bounds(p[6]-p[2]),given_over_physical=bounds(p[2]-p[5]),physical_over_blind=bounds(p[4]-p[2]))
        result[n]=item
        print(n,np.round(item['directed'][0],4),np.round(item['exchange'],4),np.round(item['physical_over_global'],6),np.round(item['given_over_physical'],6),np.round(item['physical_over_blind'],6))
    (BASE/'match.json').write_text(json.dumps(result)+'\n')
if __name__=='__main__':main()
