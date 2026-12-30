import numpy as np,sys,time
from pm8.glimpse import predict,NAMES,digest
from source import BASE
def job(i):
    return (2048,8192)[i//4],i%2,i%4>=2
def path(i):return BASE/'runs'/f'{i}.npz'
def read(i):
    with np.load(path(i)) as a:return dict(a)
def stream(length,d,solo):
    with np.load(BASE/'source.npz') as a:
        raw=[np.unpackbits(a['text'][:,:,None],axis=2).astype(float)*2-1,a['ink']/127.5-1]
    schedules=[]
    for src in range(2):
        rows=[]
        for k in range(12):
            rng=np.random.default_rng([89,88900+k,src])
            perm=rng.permuted(np.tile(np.arange(8,dtype='b'),(16384,1)),axis=1)
            rows.append(np.column_stack([perm,(rng.random(16384)<.25).astype('b')]))
        schedules.append(np.stack(rows))
    def join(l):
        return np.concatenate([l[s][:,a:a+length] for a in (0,8192) for s in ([d] if solo else [d,1-d])],1)
    y=join(raw);sch=join(schedules)
    return y,sch
def execute(y,sch,solo):
    a=sch[:,:,0];ref=np.take_along_axis(y,a[:,:,None],2)[:,:,0]
    return predict(a,ref,sch[:,:,2:8],sch[:,:,8].astype(bool),lambda t,j:y[np.arange(len(y))[:,None],t,j],solo)
def run(i):
    start=time.time();length,d,solo=job(i)
    y,s=stream(length,d,solo)
    result=execute(y,s,solo)
    result['input']=np.array([digest(y,s)],'V32')
    np.savez_compressed(path(i),**result)
    print(i,job(i),round(time.time()-start,1),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
