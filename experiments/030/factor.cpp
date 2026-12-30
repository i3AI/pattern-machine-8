// Offline attribution of two differences between Reading and Flat.
// The production code is unmodified. All predictions remain causal.
#include "../../pm8/continuous.cpp"
namespace {
using namespace continuous;
struct Pair {
    Unit<> a,b;
    void learn(double y,const double* f,const double* g,double nf,double ng,int mode){
        double error=y-a.pred;
        double alpha=.16*(mode&1?error-b.pred:error)/(mode&2?nf+ng-1:nf);
        double beta=.16*(error-b.pred)/(mode&2?nf+ng-1:ng);
        for(int j=0;j<D;j++){
            a.weights[j]+=alpha*f[j];
            b.weights[j]+=beta*g[j];
        }
    }
    double issue(const double* f,const double* g){
        a.pred=a.read(f); b.pred=b.read(g);
        return a.pred+b.pred;
    }
};
}
extern "C" void factorial(int n,const double* x,double* out){
    History<1> raw;
    History<4> wide;
    Pair pair[4];
    double f[D]{},g[D]{};
    for(int t=0;t<n;t++){
        if(t){
            double nf=1,ng=1;
            for(int j=0;j<D;j++){nf+=f[j]*f[j];ng+=g[j]*g[j];}
            for(int k=0;k<4;k++)pair[k].learn(x[t],f,g,nf,ng,k);
        }
        double lag=pair[0].b.pred;
        raw.push(x[t],f);
        wide.push(x[t],g);
        for(int k=0;k<4;k++)out[5*t+k]=pair[k].issue(f,g);
        out[5*t+4]=pair[0].a.pred+lag;
    }
}
