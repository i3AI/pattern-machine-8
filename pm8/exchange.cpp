#include "change.cpp"
namespace Exchange {
using namespace Duplex;
constexpr int K=8;
extern "C" void apply131(int n,int blocks,const double* obs,const double* z,
    double* proposals,double* gains,const int* region,
    double* score,const int* ids,double* samples){
    int d=n*4,ns=n/4;
    for(int a=0;a<blocks;a++){
        auto target=z+a*d;
        auto row=[&](int m){return proposals+(a*K+m)*d;};
        for(int m=0;m<K;m++)for(int i=0;i<ns;i++){
            auto s=gains+2*(m*ns+i);
            double g=s[1]>0?std::clamp(s[0]/s[1],0.,4.):0.;
            double sum=0,en=0,ez=0;
            auto U=row(m)+16*i;
            for(int k=0;k<16;k++)ez+=sq(U[k]-target[16*i+k])/16.;
            for(int t=32*a;t<32*a+32;t++){
                auto u=obs+4*n*t+4*i,p=u+n,y=p+n,b=y+n;
                auto out=score+((t/512)*K+m)*5*4;
                for(int j=0;j<4;j++){
                    int h=4*i+j;
                    double v=0;
                    for(int k=0;k<4;k++)v+=.5*U[4*j+k]*u[k];
                    double f=std::clamp(p[j]+g*v,-1.,1.),q=sq(y[j]-f);
                    auto stat=out+region[(t/512)*n+h]*4;
                    stat[0]+=q;stat[1]+=(1-b[j])*q;stat[2]+=ez;stat[3]+=1;
                    sum+=b[j]*(y[j]-p[j])*v;en+=b[j]*sq(v);
                    if(ids[t]>=0){
                        auto o=samples+((ids[t]*K+m)*n+h)*15;
                        o[0]=u[j];o[1]=p[j];o[2]=y[j];o[3]=b[j];o[4]=f;o[5]=g;o[6]=v;
                        for(int k=0;k<4;k++){o[7+k]=U[4*j+k];o[11+k]=target[4*h+k];}
                    }
                }
            }
            s[0]=.75*s[0]+sum;s[1]=.75*s[1]+en;
        }
    }
}
}
