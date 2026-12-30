// Prediction of changes to a local response, on top of the unaltered 122 base.
#include "plane.cpp"
namespace Modes {
using namespace Plane;
using Matrix=array<double,16>;
using Stat=array<double,2>;
// Methods here are Mode, Fast, Mean and Fixed. The last physical output is Top.
extern "C" void modes123(int n,const Map* T,const double* obs,const double* base,
 const double* trace,const Matrix* U,const double* gain,Matrix* G,Matrix* mean,
 Stat* stats,double* forecast,const int* capture,double* samples,double* alone){
    int ns=n/2-1,dim=4*ns;
    vector<double> r(dim),d(4*dim),z(dim);
    vector<Matrix> weights(4*ns);
    for(int b=0;b<16;b++){
        for(int m=0;m<4;m++)for(int i=0;i<ns;i++){
            int l=m*ns+i;
            const Matrix &g=G[b*ns+i],&u=U[l];
            double a=0;
            for(int j=0;j<16;j++)a+=u[j]*g[j];
            for(int j=0;j<16;j++)weights[l][j]=m==1?g[j]:u[j]*a;
        }
        for(int t=32*b;t<32*(b+1);t++){
            auto x=trace+(t*4+3)*dim,y=trace+(t*4+1)*dim;
            // First compute all predictions with the previous block's G.
            for(int m=0;m<4;m++){
                for(int i=0;i<ns;i++)for(int k=0;k<4;k++){
                    auto& W=weights[m*ns+i];double a=0;
                    for(int j=0;j<4;j++)a+=W[4*k+j]*x[4*i+j];
                    d[m*dim+4*i+k]=a;
                }
            }
            for(int m=0;m<5;m++){
                int h=m%4;
                for(int i=ns-1;i>=0;i--)for(int k=0;k<4;k++){
                    int j=4*i+k,l=n+2*i;
                    double c=(m==4 && i<ns-1)?0:gain[h*ns+i]*d[h*dim+j];
                    z[j]=i==ns-1?c:c+T[i][2][k]*z[l]+T[i][3][k]*z[l+1];
                    if(m==0 && capture[t]>=0)samples[capture[t]*dim+j]=c;
                }
                for(int j=0;j<n;j++)forecast[(m*512+t)*n+j]=base[t*n+j]+z[j];
            }
            for(int j=0;j<n;j++)r[j]=obs[(t+1)*n+j]-base[t*n+j];
            for(int i=0;i<ns-1;i++)for(int k=0;k<2;k++)r[n+2*i+k]=dot(T[i][2+k],r.data()+4*i);
            for(int i=0;i<ns;i++)for(int k=0;k<4;k++){
                int l=4*i+k;
                for(int j=0;j<4;j++){
                    G[(b+1)*ns+i][4*k+j]+=r[l]*x[4*i+j]/32;
                    mean[i][4*k+j]+=y[l]*x[4*i+j]/512;
                }
                for(int m=0;m<4;m++){
                    double f=d[m*dim+l];
                    auto& a=stats[m*ns+i];
                    a[0]+=f*r[l];a[1]+=f*f;
                    if(!m){
                        double c=gain[i]*f;
                        alone[(t==511?16:b)*ns+i]+=2*c*r[l]-c*c;
                    }
                }
            }
        }
    }
}
}
