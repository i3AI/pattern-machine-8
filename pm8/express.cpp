// The already trained proposal stream is shared by all expressions. No
// quantities here are fed into weight or representation updates.
#include "plane.cpp"
namespace Express {
using namespace Plane;
extern "C" void express121(int n,const double* data,const Map* T,const Row* log,
 const double* initial,const int* shuffled,double* C,double* V,double* products,
 double* gains,double* all,double* levels,double* tail){
    const int root=n/2-2,ns=root+1,top=root*4;
    vector<double> x(2*n),y(2*n),last(initial,initial+2*n-4);
    vector<double> f(n),v(n),p(2*n),numerator(ns),energy(ns);
    auto ratio=[](double c,double v){return v==0?0.:std::clamp(c/v,0.,1.);};
    for(int b=0;b<16;b++){
        double* g=gains+b*6*ns;
        double sc=0,sv=0;
        for(int j=0;j<ns;j++){sc+=C[j];sv+=V[j];g[j]=ratio(C[j],V[j]);}
        for(int j=0;j<ns;j++){
            g[2*ns+j]=ratio(sc,sv);
            g[3*ns+j]=g[shuffled[b*ns+j]];
            g[4*ns+j]=1.;g[5*ns+j]=j==root;
        }
        for(int a=0,len=n/4;len; a+=len,len/=2){
            sc=sv=0;
            for(int j=a;j<a+len;j++){sc+=C[j];sv+=V[j];}
            for(int j=a;j<a+len;j++)g[ns+j]=ratio(sc,sv);
        }
        std::fill(numerator.begin(),numerator.end(),0.);
        std::fill(energy.begin(),energy.end(),0.);
        for(int t=32*b;t<32*(b+1);t++){
            std::copy_n(data+n*t,n,x.begin());
            for(int j=0;j<root;j++)for(int k=0;k<2;k++)
                x[n+2*j+k]=dot(T[j][k],x.data()+4*j);
            for(int i=0;i<n;i++){
                const auto &w=log[b*n+i];int l=4*std::min(i/2,root);
                f[i]=w[8];
                for(int k=0;k<4;k++)f[i]+=w[k]*x[l+k]+w[4+k]*last[l+k];
            }
            for(int m=0;m<6;m++){
                for(int i=0;i<n;i++)v[i]=g[ns*m+std::min(i/2,root)]*f[i];
                std::copy_n(v.data()+n-4,4,p.data()+top);
                descend(n,root,T,v,p);
                std::copy_n(p.begin(),n,all+(m*512+t)*n);
            }
            std::copy_n(data+n*(t+1),n,y.begin());
            for(int j=0;j<root;j++)for(int k=0;k<2;k++)
                y[n+2*j+k]=dot(T[j][2+k],y.data()+4*j);
            for(int i=0;i<n;i++){
                int j=std::min(i/2,root);
                double target=j==root?y[top+i-n+4]:dot(T[j][4+i%2],y.data()+4*j);
                if(t==511){tail[2*j]+=target*f[i];tail[2*j+1]+=sq(f[i]);}
                numerator[j]+=target*f[i];energy[j]+=sq(f[i]);
                for(int m=0;m<6;m++)
                    levels[(m*16+b)*ns+j]+=sq(target-g[m*ns+j]*f[i]);
            }
            std::copy_n(x.begin(),top+4,last.begin());
        }
        for(int j=0;j<ns;j++){
            products[(b*ns+j)*2]=numerator[j];products[(b*ns+j)*2+1]=energy[j];
            C[j]=.75*C[j]+.25*numerator[j]/32;
            V[j]=.75*V[j]+.25*energy[j]/32;
        }
    }
}
}
