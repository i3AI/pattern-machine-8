"""Post-trial. Did the route carrying a physical input change at the last edit?"""
from score import *
def path_changes(W):
    W=W.astype(int)
    n=W.shape[-1]//2
    inv=W.argsort(-1)
    ids=np.broadcast_to(np.arange(n),W.shape[:-1]+(n,))
    changed=np.zeros((len(W)-1,n),bool)
    while ids[0,0]<2*n-2:
        slots=np.take_along_axis(inv,ids,-1)
        changed|=slots[1:]!=slots[:-1]
        ids=n+slots//2
    return changed.mean(1)
def main():
    results={}
    for size,n in enumerate([8,32,128]):
        rows=[]
        for i in range(size,36,3):
            w=load(i)['links']
            rows.append([path_changes(l[48:65]).mean() for l in w])
        out={name:stat(a) for name,a in zip(NAMES,np.array(rows).T)}
        results[n]=out
        print(n,{m:round(a['mean'],5) for m,a in out.items()})
    (BASE/'turnover.json').write_text(json.dumps(results,allow_nan=False)+'\n')
if __name__=='__main__':main()
