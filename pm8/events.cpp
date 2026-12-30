// 132. Physical outcomes determine event boundaries after the issued prediction.
#include "change.cpp"
namespace Events {
using namespace Duplex;
extern "C" double slow132(int n,int length,const double* data,const double* label,const Map* A,Row* w,
    Stat* e,double* h,Vec* v,Moments* m,const Down* R,double* full,double* cut){
    Tree P(n,A,w,e,h,v,m,R);
    vector<double> local(7*n/4);
    for(int t=0;t<length;t++){
        P.predict(t,data+t*n);
        std::copy_n(P.p.data(),n,full+t*n);
        for(int i=7*n/16-1;i>=0;i--)for(int k=0;k<4;k++){
            double f=P.c[4*i+k];
            if(i<3*n/8)f+=A[i][2][k]*local[n+2*i]+A[i][3][k]*local[n+2*i+1];
            local[4*i+k]=f;
        }
        std::copy_n(local.data(),n,cut+t*n);
        if(length==512 || t+1<length)P.observe(t,label+t*n);
    }
    return P.worst;
}

using Mat=array<double,16>;
inline void observation(const double *u,int n,Mat &D){
    auto p=u+n,y=p+n,b=y+n;
    for(int j=0;j<4;j++)for(int k=0;k<4;k++)D[4*j+k]=2*b[j]*(y[j]-p[j])*u[k];
}
// accumulator layout 16 sums, 16 held entries, energy, ticks, unsent flag.
extern "C" int emit132(int n,int length,int capacity,const double* obs,double* acc,int* count,
    int* flags,int* grid,double* packets,int* lost){
    int s=n/4,d=4*n;
    std::array<int,2> steps{};
    for(int t=0;t<length;t++){
        int* mark=flags+(t+512)*s;
        Mat D;
        for(int i=0;i<s;i++){
            auto a=acc+35*i;
            observation(obs+t*4*n+4*i,n,D);
            double q=0;
            for(int k=0;k<16;k++){a[k]+=D[k];a[32]+=sq(D[k]);q+=sq(a[k]);}
            double len=++a[33];
            mark[i]=len>=8 && q>1.75*a[32]?1:(len==128?2:0);
            count[0]+=(mark[i]>0);
            count[1]+=(mark[i-512*s]>0);
        }
        bool flush[2]={count[0]>=s,count[1]>=s};
        for(int h=0;h<2;h++){
            grid[2*t+h]=steps[h];if(flush[h])count[h]-=s;
        }
        for(int i=0;i<s;i++){
            observation(obs+t*4*n+4*i,n,D);
            bool close[4]={mark[i]>0,flush[0],mark[(i+1)%s]>0,mark[i-512*s]>0};
            for(int m=0;m<4;m++){
                auto a=acc+35*(m*s+i);
                if(m){for(int k=0;k<16;k++)a[k]+=D[k];a[33]++;}
                if(close[m]){
                    lost[(t/512)*4+m]+=int(a[34]);
                    for(int k=0;k<16;k++){a[16+k]=a[k]/a[33];a[k]=0;}
                    a[32]=a[33]=0;a[34]=1;
                }
                int j=(m==3);
                if(flush[j]){
                    if(steps[j]>=capacity)return -1;
                    std::copy_n(a+16,16,packets+(m*capacity+steps[j])*d+16*i);
                    a[34]=0;
                }
            }
        }
        for(int h=0;h<2;h++)steps[h]+=flush[h];
    }
    for(int h=0;h<2;h++)grid[length*2+h]=steps[h];
    return 0;
}
// Forecasts indexed by how many messages had already closed before this tick.
// No change to the gain during a 32-tick calibration interval.
extern "C" void apply132(int n,int length,const double* obs,const int* grid,const int* flags,
    const double* event,const double* physical,const double* yoked,const double* foreign,
    const double* delayed,const double* cut,double* last,double* gains,const int* region,
    double* score,const int* ids,double* samples){
    constexpr int K=8;
    int d=n*4,ns=n/4;
    for(int l=0;l<length;l+=32)for(int i=0;i<ns;i++){
        double g[K],sum[K]{},en[K]{};
        for(int m=0;m<K;m++){
            auto s=gains+2*(m*ns+i);
            g[m]=s[1]>0?std::clamp(s[0]/s[1],0.,4.):0.;
        }
        auto a=last+33*i;
        for(int t=l;t<l+32;t++){
            int h=grid[2*t]*d+16*i,k=grid[2*t+1]*d+16*i;
            auto u=obs+t*d+4*i,p=u+n,y=p+n,b=y+n;
            Mat zero{};
            const double *rows[K]={event+h,zero.data(),physical+(t/32)*d+16*i,yoked+h,foreign+h,delayed+k,a+16,cut+h};
            for(int m=0;m<K;m++){
                auto U=rows[m];
                for(int j=0;j<4;j++){
                    int r=4*i+j;
                    double v=0;
                    for(int z=0;z<4;z++)v+=.5*U[4*j+z]*u[z];
                    double f=std::clamp(p[j]+g[m]*v,-1.,1.),q=sq(y[j]-f);
                    auto stat=score+(((t/512)*K+m)*8+region[(t/512)*n+r])*4;
                    stat[0]+=q;stat[1]+=(1-b[j])*q;stat[2]+=sq(f-p[j]);stat[3]+=1;
                    sum[m]+=b[j]*(y[j]-p[j])*v;en[m]+=b[j]*sq(v);
                    if(ids[t]>=0){
                        auto o=samples+((ids[t]*K+m)*n+r)*11;
                        o[0]=u[j];o[1]=p[j];o[2]=y[j];o[3]=b[j];o[4]=f;o[5]=g[m];o[6]=v;
                        std::copy_n(U+4*j,4,o+7);
                    }
                }
            }
            Mat D;observation(u,n,D);
            a[32]++;
            for(int j=0;j<16;j++)a[j]+=D[j];
            if(flags[t*ns+i]){
                for(int j=0;j<16;j++){a[16+j]=a[j]/a[32];a[j]=0;}
                a[32]=0;
            }
        }
        for(int m=0;m<K;m++){
            auto s=gains+2*(m*ns+i);s[0]=.75*s[0]+sum[m];s[1]=.75*s[1]+en[m];
        }
    }
}
}
