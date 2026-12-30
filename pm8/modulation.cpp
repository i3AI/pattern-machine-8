// Local prediction and a single shared estimate from four peer outcomes.
#include <algorithm>
#include <cmath>
#include <array>
namespace modulation {
using V=std::array<double,2>;
using Group=std::array<V,4>;
using Bank=std::array<Group,3>;
using Matrix=std::array<Group,2>;
enum Method {Shared,Old,Stale,Fixed,Direct,Relay,Fast,Known,Local,Zero,M};
constexpr int from[]={0,1,1,2,0,2},to[]={1,0,2,1,2,0};
inline double dot(V a,V b){return a[0]*b[0]+a[1]*b[1];}
inline double step(double a,double e){return std::clamp(a+e,-2.,2.);}
inline void learn(V& w,V x,double e,double rate,double s=1){
    double d=rate*e*s/(1+s*s*dot(x,x));
    for(int i=0;i<2;i++)w[i]=step(w[i],d*x[i]);
}
using Answers=std::array<std::array<double,4>,M>;
struct Model {
    Bank base{},w{},fast{},fixed{},init{},truth{};
    Group first{},read{};
    Matrix direct[4][4]{};
    Group evidence(int a,const V* x,const double* y)const{
        Group g;
        for(int i=0;i<4;i++){
            double r=y[i]-dot(base[a][i],x[i]);
            g[i]={x[i][0]*r,x[i][1]*r};
        }
        return g;
    }
    static double pool(const Group& g,const Group& weights,const V* x){
        double top=0,power=.25;
        for(int i=0;i<4;i++){
            double z=dot(weights[i],x[i]);
            top+=dot(weights[i],g[i]);
            power+=z*z;
        }
        return std::clamp(top/power,-2.,2.);
    }
    Group apply(int route,const Group& g)const{
        Group result{};
        for(int i=0;i<4;i++)for(int j=0;j<2;j++)for(int k=0;k<4;k++)
            result[i][j]+=dot(direct[route][i][j][k],g[k]);
        return result;
    }
    Answers predict(int d,const V* x,const double* y,const V* last,const double* prev,
                    const V* dest,bool old,double* code)const{
        int a=from[d],b=to[d];
        Group g=evidence(a,x,y);
        code[0]=pool(g,w[a],x);
        code[1]=pool(evidence(a,last,prev),w[a],last);
        code[2]=pool(g,init[a],x);
        code[3]=pool(g,truth[a],x);
        Group h;
        if(d<4)h=apply(d,g);
        else{
            Group via=apply(d==4?0:3,g);
            for(auto& v:via)for(double& q:v)q*=.5;
            h=apply(d==4?2:1,via);
        }
        Answers out{};
        for(int i=0;i<4;i++){
            V f=dest[i];
            double u=dot(base[b][i],f),v=dot(w[b][i],f);
            out[Local][i]=u;
            out[Shared][i]=u+code[0]*v;
            out[Old][i]=old&&b==0?dot(first[i],f)+code[0]*dot(read[i],f):out[Shared][i];
            out[Stale][i]=u+code[1]*v;
            out[Fixed][i]=u+code[2]*dot(fixed[b][i],f);
            out[Relay][i]=u+dot(h[i],f);
            out[Direct][i]=d<4?out[Relay][i]:u;
            out[Fast][i]=dot(fast[b][i],f);
            out[Known][i]=u+code[3]*dot(truth[b][i],f);
        }
        return out;
    }
    void train(int d,const V* x,const double* y,const Answers& p,const double* code){
        int a=from[d],b=to[d];
        Group g=evidence(a,x+4*a,y+4*a);
        double power=0;
        for(auto z:g)power+=dot(z,z);
        for(int i=0;i<4;i++){
            V f=x[4*b+i];
            double target=y[4*b+i];
            learn(w[b][i],f,target-p[Shared][i],.16,code[0]);
            learn(fixed[b][i],f,target-p[Fixed][i],.16,code[2]);
            double delta=.16*(target-p[Direct][i])/(1+power*dot(f,f));
            for(int j=0;j<2;j++)for(int k=0;k<4;k++)for(int l=0;l<2;l++){
                auto& z=direct[d][i][j][k][l];
                z=step(z,delta*f[j]*g[k][l]);
            }
        }
        for(int r:{a,b})for(int i=0;i<4;i++){
            V f=x[r*4+i];
            double target=y[r*4+i];
            for(auto pair:{std::make_pair(&base,.02),std::make_pair(&fast,.8)}){
                V& v=(*pair.first)[r][i];
                learn(v,f,target-dot(v,f),pair.second);
            }
        }
    }
    void snapshot(double* p)const{
        for(auto bank:{&base,&w,&fast,&fixed})for(auto& g:*bank)for(V v:g)for(double t:v)*p++=t;
        for(auto& m:direct)for(auto& j:m)for(auto& k:j)for(V v:k)for(double t:v)*p++=t;
    }
};
}
extern "C" void modulation_run(const double* X,const double* y,const double* inverted,const double* init,
        const double* truth,const int* schedule,float* train,float* pred,float* codes,double* state){
    using namespace modulation;
    Model net;
    for(int u=0;u<12;u++)for(int i=0;i<2;i++){
        net.init[u/4][u%4][i]=net.w[u/4][u%4][i]=init[2*u+i];
        net.truth[u/4][u%4][i]=truth[2*u+i];
    }
    auto save=[](float*& p,const Answers& values){for(auto v:values)for(double z:v)*p++=z;};
    std::array<V,12> x{},last{};
    for(int t=0;t<12288;t++){
        if(t%1024==0){net.snapshot(state);state+=352;}
        if(t==4096){net.first=net.base[0];net.read=net.w[0];}
        last=x;
        for(int i=0;i<12;i++)x[i]={X[t*24+2*i],X[t*24+2*i+1]};
        const double* obs=y+t*12;
        const double* prev=t?obs-12:obs; // stale unused in training, t=0 has zero last input
        double code[4];
        if((t>=3072&&t<5120)||t>=8192){
            for(int q=0;q<(t>=8192?10:6);q++){
                int d=q<6?q:4+q%2;
                int a=4*from[d];
                double source[4];
                for(int i=0;i<4;i++)source[i]=(q>=8||(q>=6&&!i))?inverted[12*t+a+i]:obs[a+i];
                save(pred,net.predict(d,x.data()+a,source,last.data()+a,prev+a,x.data()+4*to[d],t>=4096,code));
                for(double v:code)*codes++=v;
            }
        }
        int d=schedule[t],a=4*from[d];
        auto p=net.predict(d,x.data()+a,obs+a,last.data()+a,prev+a,x.data()+4*to[d],t>=4096,code);
        save(train,p);
        net.train(d,x.data(),obs,p,code);
    }
    net.snapshot(state);
}
