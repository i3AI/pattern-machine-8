// Sample states in the existing 103 and 104 kernels. See experiments/105/build.py.
static thread_local const int* marks=nullptr;
static thread_local double* samples=nullptr;
#include <lesson.cpp>
namespace Query {
using namespace Potential;

extern "C" void train105(int n,int steps,int kind,const unsigned char* fire,const double* x,
 const double* start,double* p,const int* slots,double* saved){
    marks=slots;samples=saved;
    if(slots[0]>=0)copy_n(start,n*173,saved+slots[0]*n*173);
    if(kind==0){
        vector<double> stats(steps/B*10);
        Lesson::local104(n,steps,Lesson::Input,fire,x,start,nullptr,p,stats.data(),nullptr,nullptr);
    }else if(kind<=2){
        Timing::learn103(n,steps,kind==1?0:4,fire,x,start,p,nullptr,nullptr);
    }else{
        System sys(n);sys.restore(start);
        vector<V> next(n);
        for(int t=0;t<steps;t+=B){
            for(int a=0;a<B;a++){
                int b=t+a;
                if(slots[b]>=0)sys.save(saved+slots[b]*n*173);
                for(int i=0;i<n;i++){
                    auto& w=sys.w[i];auto& f=sys.tape[a*n+i];
                    f.u=sys.h[i];f.u[0]=x[b*n+i];
                    for(int j=5;j<D;j++)f.u[j]=sys.h[(i+n-1)%n][j];
                    emit<D>(w.q[0],f.u,f.z,Orth);
                    f.before=f.z[0];if(kind==3)f.z[0]=abs(f.before);
                    emit<D>(w.q[1],f.z,f.y,Orth);next[i]=f.y;
                    p[b*n+i]=w.a*f.y[0]+w.b;
                }
                sys.h.swap(next);
            }
            for(int i=0;i<n;i++){sys.grad[i]={};sys.back[i]={};}
            for(int a=B-1;a>=0;a--){
                for(int i=0;i<n;i++){
                    auto& w=sys.w[i];auto& g=sys.grad[i];auto& f=sys.tape[a*n+i];
                    double e=x[(t+a+1)*n+i]-p[(t+a)*n+i];
                    g.a+=e*f.y[0];g.b+=e;
                    sys.back[i][0]=w.a*e;
                    V dz=reverse_map(w.q[1],g.q[1],f.z,sys.back[i]);
                    if(kind==3 && f.before<0)dz[0]*=-1;
                    V dx=reverse_map(w.q[0],g.q[0],f.u,dz);
                    for(int j=1;j<D;j++)sys.delta[j<=4?i:(i+n-1)%n][j]=dx[j];
                }
                sys.back.swap(sys.delta);
            }
            for(int i=0;i<n;i++){
                auto& w=sys.w[i];auto& g=sys.grad[i];
                for(int j=0;j<2;j++)rotate_map<D>(w.q[j],g.q[j],Orth);
                w.a+=.2*limit(g.a/B);w.b+=.2*limit(g.b/B);
            }
        }
    }
    marks=nullptr;samples=nullptr;
}

inline V transpose(const M& q,const V& v){
    V r{};
    for(int a=0;a<D;a++)for(int b=0;b<D;b++)r[b]+=q[a][b]*v[a];
    return r;
}
// All supplied inputs are already masked. No actual outcome or unobserved
// future is available here. Spacing exceeds the longest query horizon.
extern "C" void ask105(int n,int count,int linear,int horizon,int end,int a,int b,
 const double* saved,const double* input,double* out){
    System sys(n);vector<V> next(n);vector<int> sign(n*horizon);
    for(int k=0;k<count;k++){
        for(int trial=0;trial<(end==6?1:(b<0?3:5));trial++){
            sys.restore(saved+k*n*173);
            for(int t=0;t<horizon;t++){
                for(int i=0;i<n;i++){
                    auto& w=sys.w[i];V u=sys.h[i],z;
                    u[0]=input[(k*horizon+t)*n+i];
                    if(!t && trial && i%16==(trial<=2?a:b))u[0]=trial%2?1:-1;
                    for(int j=5;j<D;j++)u[j]=sys.h[(i+n-1)%n][j];
                    emit<D>(w.q[0],u,z,Orth);
                    sign[t*n+i]=(!linear && z[0]<0)?-1:1;
                    z[0]*=sign[t*n+i];
                    emit<D>(w.q[1],z,next[i],Orth);
                }
                sys.h.swap(next);
            }
            for(int i=0;i<n;i++)sys.back[i]={};
            for(int r=0;r<n/16;r++){
                int e=((r+1)*16)%n;if(end==6)e=16*r+6;
                double* v=out+(k*(n/16)+r)*7;
                v[trial==0?0:trial+(trial<=2?1:2)]=sys.w[e].a*sys.h[e][0]+sys.w[e].b;
                sys.back[e][0]=sys.w[e].a;
            }
            if(trial)continue;
            for(int t=horizon-1;t>=0;t--){
                for(int i=0;i<n;i++){
                    auto& w=sys.w[i];
                    V dz=transpose(w.q[1],sys.back[i]);
                    dz[0]*=sign[t*n+i];
                    V dx=transpose(w.q[0],dz);
                    if(t==0 && (i%16==a||i%16==b))
                        out[(k*(n/16)+i/16)*7+(i%16==a?1:4)]=dx[0];
                    sys.delta[i][0]=0;
                    for(int j=1;j<D;j++)sys.delta[j<=4?i:(i+n-1)%n][j]=dx[j];
                }
                sys.back.swap(sys.delta);
            }
        }
    }
}
}
