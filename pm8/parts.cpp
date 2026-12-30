// Causal recurrence for 027. One state per lifetime. The branch loop clones
// the unresolved final training transition before any probe reading is used.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace {
constexpr int C=128, M=10;
enum {Parts,Whole,Slots,Fixed,Wide,Local,Old,Broken,Long,Copy};
double clip(double v,double b){return std::clamp(v,-b,b);}
int code(double v){return std::clamp(int(std::nearbyint(4*v)),-32,31);}

struct Bank {
    int key[146][32]{}, count[146]{}, last[146]{}, n=0;
    double avg[146][2]{};
    int query(const int* x,int width,int cap,int d,bool fallback,double* out,bool& hit) {
        int best=-1,minDist=1000000;
        for(int j=0;j<n;j++) {
            int dist=0;
            for(int k=0;k<width;k++){int v=key[j][k]-x[k];dist+=v*v;}
            if(dist<minDist){minDist=dist;best=j;}
        }
        hit=minDist<=25;
        for(int k=0;k<d;k++)out[k]=best>=0&&(hit||fallback)?code(avg[best][k])*.25:0;
        if(hit)return best;
        if(n<cap)best=n++;
        else {
            best=0;
            for(int j=1;j<n;j++)if(count[j]<count[best]||
                 (count[j]==count[best]&&last[j]<last[best]))best=j;
        }
        std::copy(x,x+width,key[best]);
        count[best]=0;
        return best;
    }
    void write(int j,const double* target,int d,int i) {
        last[j]=i;
        count[j]=std::min(16,count[j]+1);
        for(int k=0;k<d;k++)avg[j][k]+=(target[k]-avg[j][k])/count[j];
    }
};
struct Trace {
    int ids[36],n=0;
    double h[C]{};
    void add(int j,int sign,bool distinct=false) {
        if(!h[j])ids[n++]=j;
        h[j]=distinct?1:h[j]+sign;
    }
    void normalize(){
        double norm=0;
        for(double v:h)norm+=v*v;
        // Rebuild the active list to handle signed cancellation and repeats.
        n=0;
        if(norm)for(int j=0;j<C;j++)if(h[j]){ids[n++]=j;h[j]/=std::sqrt(norm);}
    }
};
// Exploratory build replays the same controls on whole-pattern projections.
#ifdef WHOLE_REPLAY
constexpr int carrier=1;
#else
constexpr int carrier=0;
#endif
int trace_for(int m){return m==Whole?1:(m==Slots?2:carrier);}

struct Link {
    double u[C][4]{},w[C][2][4]{};
    void reset(int j,int d,int r,const double* init,bool sender) {
        for(int a=0;a<r;a++){
            if(sender)u[j][a]=init[r*j+a];
            for(int k=0;k<d;k++)w[j][k][a]=init[(C+j*d+k)*r+a];
        }
    }
    void query(const Trace& t,int j,int d,int r,const double* local,double* out,double* z) const {
        for(int a=0;a<r;a++){
            z[a]=0;
            for(int q=0;q<t.n;q++){int b=t.ids[q];z[a]+=t.h[b]*u[b][a];}
        }
        read(j,d,r,local,out,z);
    }
    void read(int j,int d,int r,const double* local,double* out,const double* z) const {
        for(int k=0;k<d;k++){
            out[k]=local[k];
            for(int a=0;a<r;a++)out[k]+=4*w[j][k][a]*z[a];
        }
    }
    void learn(const Trace& t,int j,int d,int r,const double* y,const double* p,const double* z,bool fixed) {
        double err[2],back[4]{},nz=0,nw=0;
        for(int a=0;a<r;a++)nz+=z[a]*z[a];
        for(int k=0;k<d;k++){
            err[k]=clip((y[k]-p[k])*.25,1);
            for(int a=0;a<r;a++){
                double v=w[j][k][a]; nw+=v*v;back[a]+=v*err[k];
                w[j][k][a]=clip(v+.12*err[k]*z[a]/std::max(1.,nz),2);
            }
        }
        if(!fixed)for(int q=0;q<t.n;q++){
            int b=t.ids[q];
            for(int a=0;a<r;a++)u[b][a]=clip(u[b][a]+.12*t.h[b]*back[a]/std::max(1.,nw),2);
        }
    }
};
struct State {
    int d,step=0,key[32]{},members[10];
    double prev[2]{},lag[2]{};
    Bank bank,longbank;
    Link link[5],old;
    const double *two,*four;
    const uint8_t *table;
    uint8_t past[10][2][6]{};
    State(int d,const double* two,const double* four,const uint8_t* table):
        d(d),two(two),four(four),table(table){
        std::fill_n(members,10,-1);
        for(int j=0;j<C;j++)for(int m=0;m<5;m++)
            link[m].reset(j,d,m==Wide?4:2,m==Wide?four:two,true);
    }
    void observe(const double* x,const double* next,double* p,int* meta,double* info){
        if(step==12000)old=link[Parts];
        for(int i=16*d-1;i>=d;i--)key[i]=key[i-d];
        for(int k=0;k<d;k++){
            key[k]=step?code(x[k]-prev[k]):0;
            prev[k]=x[k];
        }
        meta[0]=bank.n;meta[1]=longbank.n;
        bool hit,unused;
        int j=bank.query(key,4*d,C,d,false,p+Local*d,hit);
        int l=longbank.query(key,16*d,d==1?146:128,d,true,p+Long*d,unused);
        meta[2]=j;meta[3]=hit;
        if(!hit){
            for(int& b:members)if(b==j)b=-1;
            for(int m=0;m<5;m++)link[m].reset(j,d,m==Wide?4:2,m==Wide?four:two,m==Slots);
        }
        Trace t[3];
        for(int age=5;age<=10&&age<=step;age++){
            int idx=(step-age)%10;
            if(members[idx]>=0)t[2].add(members[idx],1,true);
            for(int m=0;m<2;m++)for(uint8_t v:past[idx][m])t[m].add(v&127,v>=128?-1:1);
        }
        for(int m=0;m<3;m++){t[m].normalize();meta[4+m]=t[m].n;}
        members[step%10]=hit?j:-1;
        int h=0;
        for(int a=0;a<4;a++)for(int b=a+1;b<4;b++,h++){
            int part=0,all=0;
            for(int k=0;k<4*d;k++){
                int z=table[(h*4*d+k)*64+key[k]+32];
                all^=z;
                if(k/d==a||k/d==b)part^=z;
            }
            past[step%10][0][h]=part;past[step%10][1][h]=all;
        }
        double z[5][4]{};
        for(int m=0;m<=Old;m++)if(m!=Local)std::copy_n(p+Local*d,d,p+m*d);
        if(hit){
            for(int m=0;m<5;m++)link[m].query(t[trace_for(m)],j,d,m==Wide?4:2,p+Local*d,p+m*d,z[m]);
            if(step>=12000)old.read(j,d,2,p+Local*d,p+Old*d,z[0]);
        }
        for(int k=0;k<d;k++){
            p[Broken*d+k]=p[Local*d+k]+lag[k];
            lag[k]=p[k]-p[Local*d+k];
            p[Copy*d+k]=0;
        }
        for(int a=0;a<2;a++){
            info[a]=z[0][a];
            for(int k=0;k<d;k++)info[2+2*k+a]=hit?link[0].w[j][k][a]:0;
        }
        // No target is accessed until every prediction has been emitted.
        if(next){
            double y[2];
            for(int k=0;k<d;k++)y[k]=code(next[k]-x[k])*.25;
            if(hit)for(int m=0;m<5;m++)link[m].learn(t[trace_for(m)],j,d,m==Wide?4:2,y,p+m*d,z[m],m==Fixed);
            bank.write(j,y,d,step);longbank.write(l,y,d,step);
        }
        step++;
    }
};
}
extern "C" void simulate(int d,int forks,const int* bounds,const double* samples,
 const double* two,const double* four,const uint8_t* table,double* pred,int* meta,double* info){
    State initial(d,two,four,table);
    auto step=[&](State& state,int i,int next){
        state.observe(samples+i*d,next<0?nullptr:samples+next*d,pred+i*M*d,meta+i*7,info+i*(2+2*d));
    };
    for(int i=0;i<bounds[0]-1;i++)step(initial,i,i+1);
    for(int b=0;b<forks;b++){
        State branch=initial;
        step(branch,bounds[0]-1,bounds[b]);
        for(int i=bounds[b];i<bounds[b+1];i++)step(branch,i,i+1<bounds[b+1]?i+1:-1);
    }
}
