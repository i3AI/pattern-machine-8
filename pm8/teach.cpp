// Collect sub-block measurements from the existing 122 trace.
// Only needed to compare three different summaries of the same evidence.
#include "plane.cpp"
using namespace Plane;
extern "C" void teach124(int n, const Map* T, const double* trace, const double* gain,
 const double* initial, Vec* previous, Moments* blocks){
    int ns=n/2-1,root=ns-1,dim=4*ns;
    Route X(root,T,0),Y(root,T,2);
    vector<double> x(dim),y(dim);
    for(int t=0;t<512;t++){
        int b=t/32;
        auto row=trace+t*4*dim;
        std::copy_n(row+3*dim,dim,x.begin());
        std::copy_n(row+dim,dim,y.begin());
        X.measure(n,root,x);Y.measure(n,root,y);
        auto last=t?row-dim:initial;
        for(int i=0;i<root;i++){
            auto &m=blocks[b*root+i];
            for(int k=0;k<4;k++){
                int j=4*i+k;
                double e=y[j]-gain[b*(ns+1)+i]*row[j];
                for(int l=0;l<4;l++){
                    m[0][k][l]+=x[j]*Y.ext[i][l];
                    m[0][k][4+l]+=last[j]*Y.ext[i][l];
                    m[1][k][l]+=e*X.ext[i][l];
                    m[1][k][4+l]+=e*previous[i][l];
                }
            }
            previous[i]=X.ext[i];
        }
    }
}
