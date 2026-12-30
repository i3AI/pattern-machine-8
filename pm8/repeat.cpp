// Four input units. A step predicts before it can see the new outcome.
#include <array>
#include <algorithm>
#include <cmath>
#include <vector>
namespace Repeat {
using std::array;
using V=array<double,4>;
using U=array<double,16>;
using Frame=array<U,4>;
constexpr int K=10;
inline double sq(double x){return x*x;}
template<size_t N> inline double dot(const array<double,N>& a,const array<double,N>& b){
    double s=0;for(int k=0;k<N;k++)s+=a[k]*b[k];return s;
}
template<size_t N> bool normalize(array<double,N>& a){
    double d=std::sqrt(dot(a,a));if(!(d>=1.e-10))return false;
    for(auto &x:a)x/=d;return true;
}
template<size_t N> void advance(array<double,N>& a,array<double,N>& b){
    auto f=a;
    if(normalize(b)){
        for(int i=0;i<N;i++)f[i]+=b[i];
        if(normalize(f))a=f;
    }
    b.fill(0.);
}
struct Fit {
    double p=0,q=0,P=0,Q=0;
    inline double gain()const{return q>0?std::clamp(p/q,0.,4.):0.;}
    void add(double x,double y){P+=x*y;Q+=x*x;}
    void update(){p=.75*p+P;q=.75*q+Q;P=Q=0;}
};
struct Unit {
    V u{},delta{},x{},y{},p{},h{},v{},f{},bid{},mask{},code{};
    U w{},D{},E{},op{},M{};
    Frame B{},A{};
    double s=0,energy=0;
    Fit g,a;
    array<Fit,4> surprise;
    void initialize(const double *init){
        std::copy_n(init,4,u.data());
        for(int k=0;k<4;k++){
            std::copy_n(init+4+k*16,16,B[k].data());
            surprise[k].p=surprise[k].q=1.;
        }
    }
    void project(){
        s=dot(u,x);
        for(int k=0;k<4;k++)delta[k]+=s*x[k];
    }
    void predict(const Unit *src,int site,int count,bool physical){
        auto clip=[&](double z){return physical?std::clamp(z,-1.,1.):z;};
        double G=g.gain(),J=a.gain();
        for(int r=0;r<4;r++){
            double b=0,z=0;
            for(int k=0;k<count;k++)b+=src[site^k].s*w[4*r+k];
            for(int l=0;l<4;l++)z+=op[4*r+l]*x[l];
            h[r]=b;p[r]=clip(G*b);v[r]=z;f[r]=clip(p[r]+J*z);
        }
    }
    void choose(const double* coins,int mode){
        double G=g.gain(),J=a.gain();
        for(int l=0;l<4;l++){
            double power=0;
            for(int r=0;r<4;r++)power+=sq(G*w[4*r]*u[l]+J*op[4*r+l]);
            double variance=surprise[l].p/surprise[l].q;
            bid[l]=mode==5?0.:mode==9?variance:power*variance;
        }
        for(int k=0;k<4;k+=2){
            double prob=bid[k]==bid[k+1]?.5:(bid[k]>bid[k+1]?.75:.25);
            mask[k]=coins[k/2]<prob;mask[k+1]=1-mask[k];
        }
    }
    void observe(const Unit* src,int site,int count,bool physical,bool transmit){
        if(transmit)energy+=dot(x,x);
        for(int r=0;r<4;r++)if(mask[r]){
            double e=y[r]-p[r];
            g.add(h[r],y[r]);a.add(v[r],e);
            if(physical)surprise[r].add(1.,sq(y[r]-f[r]));
            for(int k=0;k<count;k++){
                double z=src[site^k].s;
                D[4*r+k]+=y[r]*z;E[4*r+k]+=z*z;
            }
            if(transmit)for(int k=0;k<4;k++)M[4*r+k]+=e*x[k];
        }
        for(int r=0;r<4;r++)x[r]=mask[r]?y[r]:f[r];
    }
    void release(int t,bool transmit,bool adaptive){
        g.update();a.update();for(auto& b:surprise)b.update();
        if(t%128==0){
            advance(u,delta);
            for(int k=0;k<16;k++){w[k]=E[k]>0?D[k]/E[k]:0.;D[k]=E[k]=0.;}
        }
        if(!transmit)return;
        for(double &z:M)z=energy>0?4*z/energy:0.;
        for(int k=0;k<4;k++){
            code[k]=dot(B[k],M);
            if(adaptive)for(int l=0;l<16;l++)A[k][l]+=M[l]*code[k];
        }
        energy=0.;M.fill(0.);
        if(adaptive && t%4096==0){
            auto next=B;
            bool ok=true;
            for(int k=0;k<4;k++){
                advance(next[k],A[k]);
                for(int l=0;l<k;l++){
                    double z=dot(next[k],next[l]);
                    for(int b=0;b<16;b++)next[k][b]-=z*next[l][b];
                }
                ok=normalize(next[k])&&ok;
            }
            if(ok)B=next;
        }
    }
    void decode(const V& predicted){
        for(int l=0;l<16;l++){
            op[l]=0.;
            for(int k=0;k<4;k++)op[l]+=B[k][l]*predicted[k];
        }
    }
};
struct Population {
    int sites,mode,depth;
    array<std::vector<Unit>,3> level;
    array<int,3> tick{};
    Population(int n,int m,const double *init):sites(n/4),mode(m),depth(m==2?1:m==1?2:3){
        for(int l=0;l<depth;l++){
            level[l].resize(sites);
            for(int i=0;i<sites;i++)level[l][i].initialize(init+(l*sites+i)*68);
        }
        // The first slow forecasts are made from an all-zero state.
        for(int l=depth-1;l>=1;l--)predict(l);
    }
    int count(int l)const{return (mode==4 || (mode==6 && l==2))?1:4;}
    void predict(int l){
        auto& units=level[l];
        for(auto& u:units)u.project();
        for(int i=0;i<sites;i++)units[i].predict(units.data(),i,count(l),l==0);
    }
    void observe(int l){
        auto& units=level[l];int t=++tick[l];
        for(int i=0;i<sites;i++)units[i].observe(units.data(),i,count(l),l==0,l+1<depth);
        if(t%32==0){
            for(auto& u:units)u.release(t,l+1<depth,mode!=3);
            if(l+1<depth){
                auto& slow=level[l+1];
                for(int i=0;i<sites;i++){slow[i].y=units[i].code;slow[i].mask.fill(1.);}
                observe(l+1);predict(l+1);
                for(int i=0;i<sites;i++)units[i].decode(slow[i].f);
            }
        }
    }
};
extern "C" Population* create137(int n,int m,const double *init){return new Population(n,m,init);}
extern "C" void destroy137(Population* p){delete p;}
extern "C" int bytes137(){return sizeof(Unit);}
extern "C" void dump137(Population* p,double* out){
    for(int l=0;l<p->depth;l++)for(auto& u:p->level[l]){
        auto put=[&](const auto& v){for(auto z:v)*out++=z;};
        for(auto& row:u.B)put(row);
        put(u.u);put(u.x);put(u.w);put(u.op);put(u.code);
        for(auto b:{u.g,u.a}){*out++=b.p;*out++=b.q;}
    }
}
// Results retain both action and prediction. No outcome is passed to choose().
extern "C" void step137(Population* p,int steps,const double* data,const double* coin,
       const int* group,double* score,const int* index,double* samples,double* trace){
    int n=p->sites*4,m=p->mode;
    for(int t=0;t<steps;t++){
        p->predict(0);
        for(int i=0;i<p->sites;i++){
            auto& u=p->level[0][i];
            u.choose(coin+t*(n/2)+2*i,m);
            for(int r=0;r<4;r++){
                int j=i*4+r;
                auto a=score+group[j]*4;
                double y=u.y[r]=data[t*n+j],e=sq(y-u.f[r]);
                a[0]+=e;a[1]+=(1-u.mask[r])*e;a[2]+=1;a[3]+=u.mask[r];
                if(index[t]>=0){
                    auto b=samples+((index[t]*K+m)*n+j)*12;
                    b[0]=u.x[r];b[1]=u.p[r];b[2]=y;b[3]=u.mask[r];b[4]=u.f[r];b[5]=u.a.gain();b[6]=u.v[r];
                    for(int k=0;k<4;k++)b[7+k]=u.op[4*r+k];
                    b[11]=u.bid[r];
                }
            }
        }
        p->observe(0);
        if(trace && (t+1)%32==0)dump137(p,trace+t/32*p->sites*p->depth*112);
    }
}
}
