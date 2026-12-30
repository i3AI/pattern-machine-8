"""Extract the unmodified Global path with two extra observations, R and final state."""
from pathlib import Path
import subprocess,tempfile
base=Path(__file__).resolve().parent
src=base.parents[1]/'pm8'
s=(src/'query.cpp').read_text()
kernel=s[s.index('        System sys(n);'):s.index('    }\n    marks=nullptr;')]
assert kernel.count('for(int j=1;j<D;j++)sys.delta')==1
kernel=kernel.replace('if(slots[b]>=0)sys.save(saved+slots[b]*n*173);','').replace(
   'for(int j=1;j<D;j++)sys.delta','r[(t+a)*n+i]=dx[0];\n                    for(int j=1;j<D;j++)sys.delta')
code="""#include "potential.cpp"
namespace Surface {
using namespace Potential;
extern "C" void meet(int n,int steps,const double* x,double* start,double* p,double* r){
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
