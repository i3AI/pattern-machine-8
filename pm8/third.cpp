// Three copies, one active trajectory. Score read-only alternative descents.
#include "duplex.cpp"
namespace Third {
using namespace Duplex;
constexpr int K=8; // Stack, Two, Clip, Last, Smooth, Cut, Stale, Given
double gain(Stat s){return s[1]>0?std::clamp(s[0]/s[1],0.,4.):0.;}
struct Top {
    int n,d;
    Tree upper;
    vector<double> U,local,z,Q;
    vector<Stat> align;
    Top(int n,const Map* A,Row* w,Stat* e,double* h,Vec* v,Moments* m,const Down* R):
      n(n),d(n*16),upper(d,A,w,e,h,v,m,R),U(K*d),local(7*d/4),z(4*n),Q(d),align(n){}
};
extern "C" Top* create134(int n,const Map* A,Row* w,Stat* e,double* h,Vec* v,Moments* m,const Down* R){
    return new Top(n,A,w,e,h,v,m,R);
}
extern "C" void destroy134(Top* t){delete t;}
extern "C" double run134(Top* S,int a,double* state,Stat* calibration,
  const double* obs,const double* middle,const double* truth,const int* region,
  double* score,const int* ids,double* examples,double* debug){
    int n=S->n,d=S->d;
    auto &upper=S->upper;
    auto last=state,smooth=last+d,fifo=smooth+d,oldZ=fifo+16*d;
    auto proposal=[&](int m){return S->U.data()+m*d;};
    upper.predict(a,last);
    for(int i=7*d/16-1;i>=0;i--)for(int k=0;k<4;k++){
        double f=upper.c[4*i+k];
        if(i<3*d/8)f+=upper.T[i][2][k]*S->local[d+2*i]+upper.T[i][3][k]*S->local[d+2*i+1];
        S->local[4*i+k]=f;
    }
    auto slot=fifo+(a%16)*d;
    for(int j=0;j<d;j++){
        proposal(0)[j]=upper.p[j];proposal(3)[j]=last[j];proposal(4)[j]=smooth[j];
        proposal(5)[j]=S->local[j];proposal(6)[j]=slot[j];slot[j]=upper.p[j];
    }
    for(int i=0;i<n/4;i++)for(int j=2;j<4;j++)proposal(7)[16*(4*i+j)+4]=2*truth[i];
    std::fill(S->Q.begin(),S->Q.end(),0.);
    for(int t=0;t<32;t++){
        auto P=middle+t*8*n,Z=P+4*n;
        auto X=t?P-4*n:oldZ;
        for(int j=0;j<4*n;j++)for(int k=0;k<4;k++)
            S->Q[j*4+k]+=((Z[j]-P[j])/32)*X[j/4*4+k];
    }
    for(int m=0;m<K;m++){
        auto U=proposal(m);auto T=calibration+m*(n+n/4);auto B=T+n;
        std::fill(S->align.begin(),S->align.end(),Stat{});
        auto cost=[&](int j){return score+((m*9+region[j])*5);};
        for(int j=0;j<n;j++){
            double loss=0;
            for(int k=0;k<16;k++)loss+=sq(U[j*16+k]-S->Q[j*16+k]);
            cost(j)[3]+=loss*(1024./16);
        }
        for(int t=0;t<32;t++){
            auto P=middle+t*8*n,Z=P+4*n;
            auto X=t?P-4*n:oldZ;
            for(int j=0;j<n;j++){
                double g=gain(T[j]),loss=0;auto &s=S->align[j];
                for(int k=4*j;k<4*j+4;k++){
                    double v=0;
                    for(int l=0;l<4;l++)v+=.5*U[k*4+l]*X[j*4+l];
                    s[0]+=(Z[k]-P[k])*v;s[1]+=sq(v);
                    double f=m==1?P[k]:std::clamp(P[k]+g*v,-1.,1.);
                    loss+=sq(Z[k]-f);S->z[k]=f;
                    if(debug)debug[(m*32+t)*4*n+k]=f;
                }
                cost(j)[2]+=8*loss;
            }
            for(int i=0;i<n/4;i++){
                double g=gain(B[i]),sum=0,en=0;
                for(int j=4*i;j<4*i+4;j++){
                    auto h=cost(j);auto W=S->z.data()+4*j;
                    double loss=0,hidden=0;
                    for(int b=t*32;b<t*32+32;b++){
                        auto x=obs+b*12*n,p=x+n,y=p+n,mask=y+n;
                        double v=0;
                        for(int k=0;k<4;k++)v+=.5*W[k]*x[4*i+k];
                        double f=std::clamp(p[j]+g*v,-1.,1.),e=sq(y[j]-f);
                        loss+=e;hidden+=(1-mask[j])*e;
                        sum+=mask[j]*(y[j]-p[j])*v;en+=mask[j]*sq(v);
                        if(ids[b]>=0){
                            auto r=examples+((ids[b]*K+m)*n+j)*12;
                            r[0]=x[j];r[1]=p[j];r[2]=y[j];r[3]=mask[j];r[4]=f;r[5]=g;r[6]=v;
                            for(int k=0;k<4;k++)r[7+k]=W[k];
                            r[11]=gain(T[j]);
                        }
                    }
                    h[0]+=loss;h[1]+=hidden;h[4]+=32;
                }
                B[i][0]=.75*B[i][0]+sum;B[i][1]=.75*B[i][1]+en;
            }
        }
        for(int j=0;j<n;j++)for(int k=0;k<2;k++)T[j][k]=.75*T[j][k]+S->align[j][k];
    }
    if(debug)std::copy_n(S->U.data(),K*d,debug+K*32*4*n);
    upper.observe(a,S->Q.data());
    for(int j=0;j<d;j++){last[j]=S->Q[j];smooth[j]=.75*smooth[j]+.25*last[j];}
    std::copy_n(middle+63*4*n,4*n,oldZ);
    return upper.worst;
}
}
