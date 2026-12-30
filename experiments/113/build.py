"""Extract the unmodified Global path with a detached structural return."""
from pathlib import Path
import subprocess,tempfile
base=Path(__file__).resolve().parent
src=base.parents[1]/'pm8'
s=(src/'query.cpp').read_text()
kernel=s[s.index('        System sys(n);'):s.index('    }\n    marks=nullptr;')]
assert kernel.count('for(int j=1;j<D;j++)sys.delta')==1
kernel=kernel.replace('if(slots[b]>=0)sys.save(saved+slots[b]*n*173);','').replace(
   'for(int j=1;j<D;j++)sys.delta','if(mode==1)r[(t+a)*n+i]=dx[0];\n                    for(int j=1;j<D;j++)sys.delta')
key='            for(int i=0;i<n;i++){sys.grad[i]={};sys.back[i]={};}'
assert kernel.count(key)==1
kernel=kernel.replace(key,"""
            if(mode!=1){
                for(auto& el:sys.back)el={};
                for(int a=B-1;a>=0;a--){
                    for(int i=0;i<n;i++){
                        auto& w=sys.w[i];auto& f=sys.tape[a*n+i];
                        int ix=(t+a)*n+i;
                        double h=mode==0?x[ix+n]:mode==2?p[ix]:
                                 mode==3?x[(t+(a+33)%B+1)*n+i]:seed[ix];
                        sys.back[i][0]=w.a*h;
                        V dz=transpose(w.q[1],sys.back[i]);
                        if(f.before<0)dz[0]*=-1;
                        V dx=transpose(w.q[0],dz);
                        r[ix]=dx[0];
                        for(int j=1;j<D;j++)sys.delta[j<=4?i:(i+n-1)%n][j]=dx[j];
                    }
                    sys.back.swap(sys.delta);
                }
            }
"""+key)
code="""#include "potential.cpp"
namespace Surface {
using namespace Potential;
"""+s[s.index("inline V transpose"):s.index("// All supplied inputs")]+"""
extern "C" void meet(int n,int steps,int mode,const double* x,double* start,double* p,double* r,const double* seed){
        constexpr int kind=3;
"""+kernel+"""
        sys.save(start);
}
}
"""
with tempfile.TemporaryDirectory() as tmp:
    c=Path(tmp)/'meet.cpp'
    c.write_text(code)
    subprocess.run(['clang++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC','-I'+str(src),str(c),'-o',str(base/'meet.so')],check=True)
