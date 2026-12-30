// Same 129 local forecasts on observed proposals for rule changes.
#include "duplex.cpp"
namespace Change {
using namespace Duplex;
extern "C" double slow130(int n,const double* data,const double* label,const Map* A,Row* w,
    Stat* e,double* h,Vec* v,Moments* m,const Down* R,double* full,double* cut){
    Tree P(n,A,w,e,h,v,m,R);
    vector<double> local(7*n/4);
    for(int t=0;t<512;t++){
        P.predict(t,data+t*n);
        std::copy_n(P.p.data(),n,full+t*n);
        for(int i=7*n/16-1;i>=0;i--)for(int k=0;k<4;k++){
            double f=P.c[4*i+k];
            if(i<3*n/8)f+=A[i][2][k]*local[n+2*i]+A[i][3][k]*local[n+2*i+1];
            local[4*i+k]=f;
        }
        std::copy_n(local.data(),n,cut+t*n);
        P.observe(t,label+t*n);
    }
    return P.worst;
}
// Aggregate actual accessible innovations. A frame contains up to 512 slow ticks.
extern "C" void encode130(int n,int blocks,const double* obs,double* z,double* raw){
    for(int t=0;t<blocks*32;t++){
        auto u=obs+t*4*n,p=u+n,y=p+n,b=y+n;
        int off=t/32*4*n;
        for(int j=0;j<n;j++){
            double r=b[j]*(y[j]-p[j])/16.;
            raw[off+16*(j/4)+4*((t/8)%4)+j%4]+=(p[j]+b[j]*(y[j]-p[j]))/8;
            for(int k=0;k<4;k++)z[off+4*j+k]+=r*u[j/4*4+k];
        }
    }
}
constexpr int K=9;
// methods Change, Base, Last, Smooth, Private, Pool, Raw, Stale, Cut.
extern "C" void compare130(int n,int blocks,const double* obs,const double* z,
    double* proposals,double* state,double* priv,double* pool,const int* region,
    double* score,const int* ids,double* samples){
    int d=n*4,ns=n/4;
    auto prev=state,smooth=prev+d,fifo=smooth+d,gains=fifo+16*d;
    for(int a=0;a<blocks;a++){
        auto target=z+a*d;
        auto row=[&](int m){return proposals+(a*K+m)*d;};
        std::copy_n(prev,d,row(2));std::copy_n(smooth,d,row(3));
        auto slot=fifo+(a%16)*d;
        std::copy_n(slot,d,row(7));std::copy_n(row(0),d,slot);
        for(int m=4;m<=5;m++){
            int size=m==4?16:d;
            auto W=m==4?priv:pool;
            for(int l=0;l<d;l+=size){
                double denom=1;
                for(int k=0;k<size;k++)denom+=sq(prev[l+k]);
                for(int j=l;j<l+size;j++){
                    auto w=W+j*size;
                    double p=0;
                    for(int k=0;k<size;k++)p+=w[k]*prev[l+k];
                    row(m)[j]=p;
                    // Independent output rows. Nothing reads the updated row until the next block.
                    double step=.5*(target[j]-p)/denom;
                    for(int k=0;k<size;k++)w[k]+=step*prev[l+k];
                }
            }
        }
        for(int k=0;k<d;k++){prev[k]=target[k];smooth[k]=.75*smooth[k]+.25*target[k];}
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
