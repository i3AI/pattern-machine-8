"""Post-scoring diagnostic. Entry into a directed adjacency and its survival."""
from score import *
def diagnostic(i):
    a=load(i);n=cfg(i)[1];o=a['at'][:,:128].astype(int)
    good=(np.roll(o,-1,axis=2)-o)%n==1
    same=(o[:,1:]==o[:,:-1])
    stay=same & np.roll(same,-1,axis=2)
    # Require that the ordered pair is new to this bond at this meeting,
    # and leave 16 further meetings for every event counted.
    start=~stay[:,:111]
    hold=np.ones_like(start);rows=[]
    for d in range(16):
        hold&=stay[:,1+d:112+d]
        if d in (0,3,15):
            rows.append(np.stack([(hold&start&mask).sum((1,2)) for mask in (good[:,1:112],~good[:,1:112])],1))
    den=np.stack([(start&mask).sum((1,2)) for mask in (good[:,1:112],~good[:,1:112])],1)
    return np.stack([den]+rows,2)
def main():
    result={}
    for j,n in enumerate(['16','64']):
        v=np.stack([diagnostic(i) for i in range(j,24,2)])
        result[n]={}
        for m in [0,1,2,3,4,8]:
            u=v[:,m];allcounts=u.sum(0)
            boot=u[draws].sum(1)
            ratio=allcounts[:,1:]/allcounts[:,:1]
            ci=np.percentile(boot[:,:,1:]/boot[:,:,:1],[2.5,97.5],axis=0)
            print(n,NAMES[m],allcounts[:,0],ratio.round(3))
            result[n][NAMES[m]]=dict(worlds=u.tolist(),total=allcounts.tolist(),rate=ratio.tolist(),ci=ci.tolist())
    (BASE/'survival.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
