// Closed-loop version of synchronous Global (105). One masked roll forward,
// one transpose roll back. Only cells on the causal cone of each endpoint.
#include "potential.cpp"
namespace Loop {
using namespace Potential;
inline V transpose(const M& q,const V& v){
    V r{};
    for(int a=0;a<D;a++)for(int b=0;b<D;b++)r[b]+=q[a][b]*v[a];
    return r;
}
void ask(const System& s,const double* row,int d,bool cue,double* out){
    const int n=s.n,h=d+3,A=cue?14:16-d;
    for(int l=0;l<n;l+=16){
        int endpoint=(l+16)%n;
        // j indexes position l+16-j. All other sections lie outside this cone.
        int sign[11][11];
        V a[12]{},b[12]{};
        V* now=a;V* next=b;
        for(int j=0;j<=h;j++)now[j]=s.h[(l+16-j)%n];
        for(int t=0;t<h;t++){
            for(int j=0;j<h-t;j++){
                int i=(l+16-j)%n;
                auto& w=s.w[i];V u=now[j],z;
                bool mask=i%16==A||(!cue&&i%16==A+1);
                u[0]=(t||mask)?0:row[i];
                for(int k=5;k<D;k++)u[k]=now[j+1][k];
                emit<D>(w.q[0],u,z,Orth);
                sign[t][j]=z[0]<0?-1:1;z[0]=abs(z[0]);
                emit<D>(w.q[1],z,next[j],Orth);
            }
            swap(now,next);
        }
        now[0]={};now[0][0]=s.w[endpoint].a;
        for(int t=h-1;t>=0;t--){
            next[0]={};next[h-t]={};
            for(int j=0;j<h-t;j++){
                auto& w=s.w[(l+16-j)%n];
                V dz=transpose(w.q[1],now[j]);
                dz[0]*=sign[t][j];
                V dx=transpose(w.q[0],dz);
                if(!t && j==16-A)out[0]=dx[0];
                if(!t && !cue && j==15-A)out[1]=dx[0];
                next[j][0]=0;
                for(int k=1;k<D;k++)next[j+(k>4)][k]=dx[k];
            }
            swap(now,next);
        }
        out+=cue?1:2;
    }
}
void forward(System& s,const double* x,double* p,vector<V>& next,int t){
    int n=s.n;
    for(int i=0;i<n;i++){
        auto& w=s.w[i];auto& f=s.tape[t*n+i];
        f.u=s.h[i];f.u[0]=x[i];
        for(int j=5;j<D;j++)f.u[j]=s.h[(i+n-1)%n][j];
        emit<D>(w.q[0],f.u,f.z,Orth);
        f.before=f.z[0];f.z[0]=abs(f.before);
        emit<D>(w.q[1],f.z,f.y,Orth);next[i]=f.y;
        p[i]=w.a*f.y[0]+w.b;
    }
    s.h.swap(next);
}
void release(System& sys,const double* x,const double* p){
    int n=sys.n;
    for(int i=0;i<n;i++){sys.grad[i]={};sys.back[i]={};}
    for(int a=B-1;a>=0;a--){
        for(int i=0;i<n;i++){
            auto& w=sys.w[i];auto& g=sys.grad[i];auto& f=sys.tape[a*n+i];
            double e=x[(a+1)*n+i]-p[a*n+i];
            g.a+=e*f.y[0];g.b+=e;
            sys.back[i][0]=w.a*e;
            V dz=reverse_map(w.q[1],g.q[1],f.z,sys.back[i]);
            if(f.before<0)dz[0]*=-1;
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
extern "C" void live110(int n,int steps,int mode,double* x,const double* init,const int* dist,
 const signed char* plan,const signed char* replay,double* p,double* slopes,signed char* actions,
 const int* marks,double* saved){
    System s(n);s.restore(init);vector<V> next(n);int groups=n/16;
    for(int t=0;t<steps;t++){
        int d=dist[t],u=t*n;
        if(d && mode!=4){
            double* q=slopes+t*groups*2;
            if(mode!=2)ask(s,x+u,d,false,q);
            for(int r=0;r<groups;r++){
                int a=u+r*16+16-d,k=t*groups+r;
                auto* f=plan+8*k;
                int j,z;
                if(mode==2){
                    j=f[7]?f[3]:replay[2*(k-B*groups)];
                    z=f[7]?f[4]:replay[2*(k-B*groups)+1];
                }else{
                    j=abs(q[2*r])==abs(q[2*r+1])?f[1]:int(abs(q[2*r+1])>abs(q[2*r]));
                    double v=q[2*r+j];
                    z=v==0?f[2]:f[0]*(v>0?1:-1);
                    if(mode==3 && f[5]){j=f[3];z=f[4];}
                }
                actions[k*2]=j;actions[k*2+1]=z;
                x[a+j]=z;
                int selected=x[u+r*16+14]<0;
                x[u+(d+3)*n+(16*r+16)%n]=f[6]*x[a+selected];
            }
        }
        if(t && t%B==0)release(s,x+u-B*n,p+u-B*n);
        forward(s,x+u,p+u,next,t%B);
        if(marks[t]>=0)s.save(saved+marks[t]*n*173);
    }
    release(s,x+(steps-B)*n,p+(steps-B)*n);
}
extern "C" void probe110(int n,int steps,const double* x,const double* start,const int* marks,
 double* p,double* source,double* cue){
    System s(n);s.restore(start);vector<V> next(n);
    for(int t=0;t<steps;t++){
        if(marks[t]>=0){
            int off=marks[t]*(n/16);
            ask(s,x+t*n,4,false,source+2*off);
            ask(s,x+t*n,4,true,cue+off);
        }
        forward(s,x+t*n,p+t*n,next,0);
    }
}
}
