"""Exploratory replay with supplied histories of the public code."""
from score import *
import subprocess,tempfile

def run_replay(lib,k):
    n=128
    a=load(k,n)
    c=settings(k,n)
    out=[]
    for order in range(2):
        x=experience(k,order)
        z=np.ascontiguousarray(a[f'log{order}'][:,:,:3],dtype=float)
        f=ct.CDLL(lib).population
        f.argtypes=[ct.c_int]*3+[ct.c_void_p]*8
        f.restype=None
        series=[]
        for j,h in enumerate([z,np.roll(z,8,axis=1),np.repeat(z[:1],512,0),np.repeat(np.roll(z[:1],8,axis=1),512,0)]):
            loss=np.empty((len(x)-1,2))
            ex=np.empty_like(loss)
            f(n,len(x),2,*(p.ctypes.data for p in (x,*c,loss,ex,h)))
            if j in (0,2):
                assert np.max(abs(loss-a[f'loss{order}'][j]))<1e-5
                assert np.max(abs(ex-a[f'ex{order}'][j]))<1e-5
            series.append([np.concatenate([loss[(i+(order^d))*L:(i+(order^d)+1)*L-1,0] for i in (0,2)]).mean() for d in (0,1)])
        out.append(series)
    return out

def main():
    source=(BASE.parents[1]/'pm8/population.cpp').read_text()
    marker='if(trials) for(int i=0;i<n;i++){'
    assert source.count(marker)==1
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'play.cpp'
        p.write_text(source.replace(marker,'for(int i=0;i<n;i++)for(int j=0;j<3;j++)v[i][j]=log[(b*n+i)*3+j];\n        '+marker))
        lib=str(p.with_suffix('.so'))
        subprocess.run(['clang++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(p),'-o',lib],check=True)
        a=np.array([run_replay(lib,k) for k in range(12)])
    result={'loss':a.tolist()}
    for d in range(2):
        live,swap,fixed,swap0=a[:,:,:,d].mean(1).T
        for tag,v in [('live',swap-live),('fixed',swap0-fixed),('adjusted',(swap-live)-(swap0-fixed))]:
            s=stat(100*v/live)
            result[f'{d}-{tag}']=s
            print(DOM[d],tag,s['mean'],s['lo'],s['hi'])
    (BASE/'rotation.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
