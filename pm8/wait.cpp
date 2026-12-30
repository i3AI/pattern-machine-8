// Reuse the original scatter and history updates, adding a private recurrent route.
#include "history.cpp"
namespace Waiting {
using namespace History;
enum Type {Probe,Isotropic,Plain,Tied,Cut,Frozen,Move};
struct Step { V x,y,g,r,c; double p; };
struct Tape2 { Step f[B][N]; };
double roll(const Ring& w,const State& init,const double* x,int keep,
            Tape2* tape=nullptr,double* pred=nullptr){
    State h=init,v;
    double total=0;
    for(int t=0;t<B;t++){
        for(int i=0;i<N;i++){
            V u=h[(i+N-1)%N];
            for(int a=1;a<=keep;a++)u[a]=h[i][a];
            u[0]=x[t*N+i];
            emit<D>(w[i].q[u[0]>=0],u,v[i],Orth);
            double p=w[i].a*v[i][0]+w[i].b;
            total+=sq(p-x[(t+1)*N+i]);
            if(tape){
                auto& f=tape->f[t][i];
                f.x=u;f.y=v[i];f.p=p;
            }
            if(pred)pred[t*N+i]=p;
        }
        h=v;
    }
    return total*.5;
}
double score(const Op& alt,const Step& f,double actual,int mode){
    V v;
    emit<D>(alt.q[f.x[0]>=0],f.x,v,Orth);
    double u=.5*(sq(actual-f.p)-sq(actual-alt.b-alt.a*v[0])),proj=0;
    for(int j=1;j<D;j++){
        double d=v[j]-f.y[j];
        u+=f.g[j]*d;
        if(mode==Isotropic)u-=.5*f.c[j]*d*d;
        else proj+=f.r[j]*d;
    }
    return u-.5*proj*proj;
}
// Backward influence of a single forecast on all potential source readings.
// Flipping a private sign also changes its matrix, so explicitly replace that site's output.
void flips(const Ring& w,Tape2& tape,int keep,int dist,const double* x,double* dp){
    for(int t=20;t<=62;t+=6){
        int chosen=x[(t-2)*N+14]>0?0:1;
        State adj{};
        for(int lag=0;lag<=dist+9;lag++){
            int s=t-lag;
            if(lag){
                for(int y=0;y<2;y++){
                    int site=N-dist+y;
                    int wait=lag-dist+y;
                    if(wait<0||wait>=10)continue;
                    auto& f=tape.f[s][site];
                    V v,u=f.x;u[0]=-u[0];
                    emit<D>(w[site].q[u[0]>=0],u,v,Orth);
                    double p=0;
                    for(int j=1;j<D;j++)p+=adj[site][j]*(v[j]-f.y[j]);
                    dp[((t-20)/6*2+(chosen^y))*10+wait]=p;
                }
            }
            State next{};
            for(int i=0;i<N;i++){
                const auto& q=w[i].q[x[s*N+i]>=0];
                adj[i][0]=(!lag&&!i)?w[0].a:0;
                for(int j=1;j<D;j++){
                    double a=0;
                    for(int l=0;l<D;l++)a+=q[l][j]*adj[i][l];
                    next[j<=keep?i:(i+N-1)%N][j]=a;
                }
            }
            adj=next;
        }
    }
}
extern "C" void wait_unit(int mode,int nb,int phase,int dist,const double* x,
    const double* init,const double* eps,const signed char* controlled,double* pred,double* dp,
    double* pick,double* stats,double* debug){
    constexpr int P=2*D*D+2;
    int keep=mode==Move?0:4;
    bool retrieval=mode==Probe||mode==Isotropic||mode==Move;
    Ring w{},bank[K]{},shadow{};
    State h{};
    int dates[K]{},count=0;
    for(int i=0;i<N;i++){
        for(int a=0;a<D;a++)for(int b=0;b<D;b++)
            w[i].q[0][a][b]=w[i].q[1][a][b]=init[(i*D+a)*D+b];
        w[i].a=.1;
    }
    vector<Tape2> memory(1);auto& tape=memory[0];
    for(int s=0;s<nb;s++){
        const double* data=x+s*B*N;
        auto* rec=stats+4*s;
        if(debug)for(int i=0;i<N;i++){
            auto* row=debug+(s*N+i)*(P+D);
            for(int l=0;l<2;l++)for(int a=0;a<D;a++)for(int b=0;b<D;b++)
                row[(l*D+a)*D+b]=w[i].q[l][a][b];
            row[P-2]=w[i].a;row[P-1]=w[i].b;
            for(int j=0;j<D;j++)row[P+j]=h[i][j];
        }
        double org=roll(w,h,data,keep,&tape,pred+s*B*N);
        if(s&&retrieval&&stats[(s-1)*4+3]>0)rec[2]=roll(shadow,h,data,keep)-org;
        if((mode<=Plain||mode==Move)&&controlled[s])flips(w,tape,keep,dist,data,dp+s*160);
        Ring grad{},next=w;
        State g{},r{},c{};
        for(int t=B-1;t>=0;t--){
            for(int i=0;i<N;i++){
                auto& f=tape.f[t][i];
                auto& a=grad[i];
                int l=(mode==Tied)?0:f.x[0]>=0;
                double e=data[(t+1)*N+i]-f.p;
                a.a+=e*f.y[0];a.b+=e;
                f.g=g[i];f.g[0]=w[i].a*e;
                f.r=r[i];f.r[0]=w[i].a*eps[(s*B+t)*N+i];
                f.c=c[i];f.c[0]=sq(w[i].a);
                for(int j=0;j<D;j++)for(int b=0;b<D;b++)a.q[l][j][b]+=f.g[j]*f.x[b];
            }
            if(mode==Frozen)continue;
            for(int i=0;i<N;i++){
                auto& f=tape.f[t][i];
                const auto& q=w[i].q[f.x[0]>=0];
                double scale=0;
                for(int j=1;j<D;j++){
                    double a=0,b=0;
                    for(int l=0;l<D;l++){
                        a+=q[l][j]*f.g[l];
                        b+=q[l][j]*f.r[l];
                        if(mode==Isotropic)scale+=sq(q[l][j])*f.c[l];
                    }
                    int src=j<=keep?i:(i+N-1)%N;
                    g[src][j]=(mode==Cut&&j>keep)?0:a;
                    r[src][j]=b;
                }
                if(mode==Isotropic)for(int j=1;j<D;j++)
                    c[j<=keep?i:(i+N-1)%N][j]=scale/(D-1);
            }
        }
        for(int i=0;i<N;i++){
            auto& a=next[i];auto& u=grad[i];
            if(mode!=Frozen)for(int l=0;l<(mode==Tied?1:2);l++)
                rotate_map<D>(a.q[l],u.q[l],Orth);
            if(mode==Tied)a.q[1]=a.q[0];
            a.a+=.2*limit(u.a/B);a.b+=.2*limit(u.b/B);
        }
        if(retrieval){
            shadow=next;
            Ring chosen=w;
            for(int i=0;i<N;i++){
                int slot=-1;double best=0;
                for(int j=0;j<min(count,K);j++){
                    double v=0;
                    for(int t=0;t<B;t++)v+=score(bank[j][i],tape.f[t][i],data[(t+1)*N+i],mode);
                    if(v>best){best=v;slot=j;}
                }
                auto* p=pick+2*(s*N+i);p[1]=best;
                if(best>log(16.*K)){
                    p[0]=dates[slot];rec[0]+=best;rec[3]++;
                    chosen[i]=next[i]=bank[slot][i];
                }
            }
            if(rec[3]>0)rec[1]=org-roll(chosen,h,data,keep);
            if(s>=phase&&(s-phase)%79==0){
                bank[count%K]=w;dates[count%K]=s;count++;
            }
        }
        for(int i=0;i<N;i++)h[i]=tape.f[B-1][i].y;
        w=next;
    }
}
}
