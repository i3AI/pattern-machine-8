// Frozen probes of the existing Fold unit. Incoming basis changes are
// already composed into the first matrix (also for the initial emission).
#include "lesson.cpp"
namespace Boundary {
using namespace Potential;
extern "C" void roll107(int n,int steps,const double* initial,const double* x,double* p,double* hist){
    System sys(n);sys.restore(initial);
    for(int t=0;t<steps;t++){
        for(int i=0;i<n;i++){
            V u=sys.h[i],z;
            for(int j=5;j<9;j++)u[j]=sys.h[(i+n-1)%n][j];
            u[0]=x[t*n+i];
            auto& w=sys.w[i];
            emit<9>(w.q[0],u,z,Orth);
            z[0]=abs(z[0]);
            emit<9>(w.q[1],z,sys.delta[i],Orth);
            p[t*n+i]=w.a*sys.delta[i][0]+w.b;
            copy_n(sys.delta[i].begin(),9,hist+(t*n+i)*9);
        }
        sys.h.swap(sys.delta);
    }
}
}
