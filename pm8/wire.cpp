// Local prediction between adjacent computations, 136.
#include "duplex.cpp"
namespace Wire {
using namespace Duplex;
constexpr int K=9; // Peer, Two, Dense, Own, Fixed, Direct, Stale, Given, Mean
constexpr int L=64, H=5*L+1, G=2*L*L+1;
double inner(const double* x,const double* y){
    double v=0;
    for(int i=0;i<L;i++)v+=x[i]*y[i];
    return v;
}
void unit(double *dst,const double *x){
    double a=std::sqrt(inner(x,x));
    if(a>0)for(int i=0;i<L;i++)dst[i]=x[i]/a;
}
extern "C" void contacts136(int n,int tick,double *links,double *full,
    const double *last,const double *stale,const double *current,double *proposals){
    // Forward computes only predictions. Reverse sees newly measured observations.
    int sites=n/4,count=3*sites;
    for(int i=0;i<sites;i++)for(int k=0;k<3;k++){
        int id=i*3+k,j=i^ (k+1); // every other site in a group of four
        auto x=last+j*L;
        for(int m=0;m<3;m++){
            auto u=links+(m*count+id)*H,v=u+L,w=v+L,A=w+L,D=A+L,e=D+L;
            double s=inner(u,x);
            if(!current){
                auto f=proposals+((m==0?0:m+2)*sites+i)*L;
                for(int l=0;l<L;l++)f[l]+=w[l]*s;
                if(m==0){
                    double z=inner(u,stale+j*L);
                    auto q=proposals+(6*sites+i)*L;
                    for(int l=0;l<L;l++)q[l]+=w[l]*z;
                }
            }else{
                auto y=current+i*L;
                double b=m==0?inner(v,y):s;
                for(int l=0;l<L;l++){
                    A[l]+=x[l]*b;D[l]+=y[l]*s;
                }
                *e+=s*s;
                if(tick%128==127){
                    unit(v,D);
                    if(m!=2){
                        unit(A,A);
                        for(int l=0;l<L;l++)A[l]+=u[l];
                        unit(u,A);
                    }
                    for(int l=0;l<L;l++)w[l]=*e>0?D[l]/(*e):0;
                    std::fill(A,e+1,0.);
                }
            }
        }
        auto W=full+id*G,D=W+L*L,e=D+L*L;
        if(!current){
            for(int l=0;l<L;l++)proposals[(2*sites+i)*L+l]+=inner(W+l*L,x);
        }else{
            auto y=current+i*L;
            for(int l=0;l<L;l++)for(int a=0;a<L;a++)D[l*L+a]+=y[l]*x[a];
            *e+=inner(x,x);
            if(tick%128==127){
                for(int l=0;l<L*L;l++)W[l]=*e>0?D[l]*L/(*e):0;
                std::fill(D,e+1,0.);
            }
        }
    }
}
double gain(Stat s){return s[1]>0?std::clamp(s[0]/s[1],0.,4.):0.;}
struct Top {
    int n,d;
    Tree upper;
    vector<double> U,local,z,Q;
    vector<Stat> align;
    Top(int n,const Map* A,Row* w,Stat* e,double* h,Vec* v,Moments* m,const Down* R):
      n(n),d(n*16),upper(d,A,w,e,h,v,m,R),U(K*d),local(7*d/4),z(4*n),Q(d),align(n){}
};
extern "C" Top* create136(int n,const Map* A,Row* w,Stat* e,double* h,Vec* v,Moments* m,const Down* R){
    return new Top(n,A,w,e,h,v,m,R);
}
extern "C" void destroy136(Top* t){delete t;}
extern "C" double run136(Top* S,int a,double* state,Stat* calibration,
  const double* obs,const double* middle,const double* truth,const int* region,
  double* score,const int* ids,double* examples,double* debug,double* links,double* full){
    int n=S->n,d=S->d;
    auto &upper=S->upper;
    auto last=state,stale=last+d,mean=stale+d,oldZ=mean+d;
    auto proposal=[&](int m){return S->U.data()+m*d;};
    std::fill(S->U.begin(),S->U.end(),0.);
    upper.predict(a,last);
    contacts136(n,a,links,full,last,stale,nullptr,S->U.data());
    std::copy_n(upper.p.data(),d,proposal(5));
    std::copy_n(mean,d,proposal(8));
    vector<double> C(d);
    for(int i=0;i<n/4;i++)for(int j=2;j<4;j++)proposal(7)[16*(4*i+j)+4]=2*truth[i];
    std::fill(S->Q.begin(),S->Q.end(),0.);
    for(int t=0;t<32;t++){
        auto P=middle+t*8*n,Z=P+4*n;
        auto X=t?P-4*n:oldZ;
        for(int j=0;j<4*n;j++)for(int k=0;k<4;k++){
            C[j*4+k]+=X[j]*X[j/4*4+k]/32;
            S->Q[j*4+k]+=((Z[j]-P[j])/32)*X[j/4*4+k];
        }
    }
    for(int j=0;j<n;j++){
        auto c=C.data()+16*j;
        double e=c[0]+c[5]+c[10]+c[15];
        for(int k=0;k<16;k++){
            auto &q=S->Q[j*16+k];q=e>0?4*q/e:0;
        }
    }
    for(int m=0;m<K;m++){
        auto U=proposal(m);auto T=calibration+m*(n+n/4);auto B=T+n;
        std::fill(S->align.begin(),S->align.end(),Stat{});
        auto cost=[&](int j){return score+((m*9+region[j])*7);};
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
                    cost(j)[5]+=8*sq(Z[k]-P[k]-2*v);
                    double f=m==1?P[k]:std::clamp(P[k]+g*v,-1.,1.);
                    loss+=sq(Z[k]-f);S->z[k]=f;
                    if(debug)debug[(m*32+t)*4*n+k]=f;
                }
                cost(j)[2]+=8*loss;cost(j)[6]+=32*(g>=4);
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
    contacts136(n,a,links,full,last,stale,S->Q.data(),nullptr);
    for(int j=0;j<d;j++){stale[j]=last[j];last[j]=S->Q[j];mean[j]=.75*mean[j]+.25*last[j];}
    std::copy_n(middle+63*4*n,4*n,oldZ);
    return upper.worst;
}
}
