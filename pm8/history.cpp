// One version of the 096 unit. Reuse the original forward and Cayley routines.
#include "scatter.cpp"
namespace History {
constexpr int D=9,K=8;
using V=Vec<D>;
using M=Mat<D>;
struct Op { M q[2]; double a,b; };
using Ring=array<Op,N>;
using State=array<V,N>;
enum Rule {Full, Slope, Scalar, Own, Shift, Adapt, Joint};
struct F { V x,y,g; M H; double p,lambda; };
struct Tape { F f[B][N]; };
inline double sq(double x){return x*x;}
double replay(const Ring& w,const State& state,const double* x,double* site=nullptr,Tape* buf=nullptr,double* samples=nullptr){
    State h=state,f;
    double loss=0;
    for(int t=0;t<B;t++){
        for(int i=0;i<N;i++){
            const auto& u=w[i];
            int k=t*N+i;
            auto& v=h[(i+N-1)%N];
            v[0]=x[k];
            emit<D>(u.q[x[k]>=0],v,f[i],Orth);
            double p=u.a*f[i][0]+u.b;
            if(buf){
                auto& r=buf->f[t][i];
                r.x=v;r.y=f[i];r.p=p;
            }
            double l=sq(p-x[k+N]);
            loss+=l;
            if(site)site[i]+=l;
            if(samples && (i==0||i==6||i==5)) samples[3*t+(i==0?0:i==6?1:2)]=p;
        }
        h=f;
    }
    return loss*.5;
}
inline void curvature(const M& q,const M& H,M& r){
    M temp{};
    for(int i=0;i<D;i++)for(int k=0;k<D;k++)
        for(int j=1;j<D;j++)temp[i][j]+=H[i][k]*q[k][j];
    for(int i=1;i<D;i++)for(int j=1;j<=i;j++){
        double a=0;
        for(int k=0;k<D;k++)a+=q[k][i]*temp[k][j];
        r[i][j]=r[j][i]=a;
    }
}
inline double value(const Op& old, const F& f, const F& ret,double y,int mode){
    V d;
    emit<D>(old.q[f.x[0]>=0],f.x,d,Orth);
    double v=.5*(sq(y-f.p)-sq(y-(old.a*d[0]+old.b)));
    if(mode==Own)return v;
    for(int j=1;j<D;j++)d[j]-=f.y[j];
    for(int i=1;i<D;i++){
        double h=0;
        if(mode==Full||mode==Shift)
            for(int j=1;j<D;j++)h+=ret.H[i][j]*d[j];
        if(mode==Scalar)h=ret.lambda*d[i];
        v+=d[i]*(ret.g[i]-.5*h);
    }
    return v;
}
extern "C" void history(int mode,int blocks,int phase,const double* x,const double* init,
    double* loss,double* pred,double* pick,double* stats,double* debug){
    constexpr int P=2*D*D+2;
    static_assert(sizeof(Op)==P*sizeof(double));
    Ring w{},bank[K]{},shadow{};
    State state{};
    int dates[K]{},count=0;
    const double threshold=log(16.*K);
    for(int i=0;i<N;i++){
        for(int a=0;a<D;a++)for(int b=0;b<D;b++)
            w[i].q[0][a][b]=w[i].q[1][a][b]=init[(i*D+a)*D+b];
        w[i].a=.1;
    }
    vector<Tape> memory(1);
    auto& tape=memory[0];
    for(int s=0;s<blocks;s++){
        const double* data=x+s*B*N;
        auto* rec=stats+8*s;
        if(debug)for(int i=0;i<N;i++){
            auto* row=debug+(s*N+i)*(P+D);
            for(int h=0;h<2;h++)for(int r=0;r<D;r++)for(int c=0;c<D;c++)
                row[(h*D+r)*D+c]=w[i].q[h][r][c];
            row[P-2]=w[i].a;row[P-1]=w[i].b;
            for(int j=0;j<D;j++)row[P+j]=state[i][j];
        }
        double org=replay(w,state,data,loss+s*N,&tape,pred+s*B*3);
        rec[0]=org;
        if(mode==Full&&s)rec[1]=replay(shadow,state,data)-org;
        Ring grad{},next=w;
        State g{};
        array<M,N> H{};
        array<double,N> lambda{};
        for(int t=B-1;t>=0;t--){
            for(int i=0;i<N;i++){
                auto& f=tape.f[t][i];
                auto& u=w[i];
                auto& r=grad[i];
                int h=f.x[0]>=0;
                double e=data[(t+1)*N+i]-f.p;
                r.a+=e*f.y[0];r.b+=e;
                f.g=g[i];f.g[0]=u.a*e;
                for(int a=0;a<D;a++)for(int b=0;b<D;b++)r.q[h][a][b]+=f.g[a]*f.x[b];
                if(mode==Full||mode==Shift){f.H=H[i];f.H[0][0]=sq(u.a);}
                if(mode==Scalar)f.lambda=lambda[i];
            }
            for(int i=0;i<N;i++){
                auto& f=tape.f[t][i];
                auto& q=w[i].q[f.x[0]>=0];
                int prev=(i+N-1)%N;
                for(int c=1;c<D;c++){
                    double a=0;
                    for(int r=0;r<D;r++)a+=q[r][c]*f.g[r];
                    g[prev][c]=a;
                }
                if(mode==Full||mode==Shift)curvature(q,f.H,H[prev]);
                if(mode==Scalar){
                    double n=1-sq(q[0][0]);
                    lambda[prev]=(sq(w[i].a)*n+f.lambda*(D-1-n))/(D-1);
                }
            }
        }
        for(int i=0;i<N;i++){
            auto& a=next[i];auto& r=grad[i];
            for(int h=0;h<2;h++)rotate_map<D>(a.q[h],r.q[h],Orth);
            a.a+=.2*limit(r.a/B); a.b+=.2*limit(r.b/B);
        }
        if(mode==Full)shadow=next;
        int slots=min(K,count),whole=-1,changes=0;
        double best=0;
        if(mode==Joint||mode==Full){
            for(int j=0;j<slots;j++){
                double v=org-replay(bank[j],state,data);
                if(v>best){best=v;whole=j;}
            }
            rec[2]=best;
            if(mode==Joint&&best>threshold)next=bank[whole];
        }
        Ring chosen=w;
        for(int i=0;i<N;i++){
            double vote=0;int which=-1;
            if(mode==Joint){vote=best;which=whole;}
            if(mode<Adapt){
                for(int j=0;j<slots;j++){
                    double sum=0;
                    for(int t=0;t<B;t++){
                        auto& f=tape.f[t][i];
                        auto& a=tape.f[t][mode==Shift?(i+8)%N:i];
                        sum+=value(bank[j][i],f,a,data[(t+1)*N+i],mode);
                    }
                    if(sum>vote){vote=sum;which=j;}
                }
            }
            auto* p=pick+(s*N+i)*2;p[0]=-1;p[1]=vote;
            if(vote>threshold){
                p[0]=dates[which];
                next[i]=chosen[i]=bank[which][i];changes++;
                if(mode==Full){
                    rec[3]+=vote;
                    Ring one=w;one[i]=next[i];
                    rec[4]+=org-replay(one,state,data);
                }
            }
        }
        if(mode==Full&&changes)rec[5]=org-replay(chosen,state,data);
        rec[6]=changes;
        rec[7]=whole<0?-1:dates[whole];
        if(s>=phase&&(s-phase)%79==0){
            bank[count%K]=w;dates[count%K]=s;count++;
        }
        for(int i=0;i<N;i++)state[i]=tape.f[B-1][i].y;
        w=next;
    }
}
}
