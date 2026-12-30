// All maps are written as output rows x input columns. No hidden observation is
// passed to update(). A probe uses exactly one observation and a fixed reader.
#include <cmath>
#include <algorithm>
#include <array>
namespace pm {
using V=std::array<double,3>;
using W=std::array<double,6>;
using Link=std::array<double,9>;
using Ports=std::array<W,3>;
enum {Shared,Old,Anchor,Free,Relay,Wide,Stale,Cut,M};
constexpr int src[]={0,2,1,0,1,2},dst[]={2,0,0,1,2,1};
inline double q(double x,int max,double h){
    return std::clamp(std::nearbyint(x/h),-double(max),double(max))*h;
}
template<int D> V emit(const std::array<double,3*D>& w,const V& x){
    V z{};
    for(int j=0;j<D;j++){
        for(int i=0;i<3;i++)z[j]+=w[D*i+j]*x[i];
        if constexpr(D==2)z[j]=q(z[j],31,.1);
    }
    return z;
}
template<int D> V read(const std::array<double,3*D>& w,const V& x){
    V y{};
    for(int i=0;i<3;i++){
        for(int j=0;j<D;j++)y[i]+=w[D*i+j]*x[j];
        y[i]=std::clamp(y[i],-2.1,2.1);
    }
    return y;
}
inline V minus(const V& a,const V& b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
inline double norm(const V& z){return z[0]*z[0]+z[1]*z[1]+z[2]*z[2];}
template<int D> void change(std::array<double,3*D>& w,const V& error,const V& z){
    double step=.16/(1+norm(z));
    for(int i=0;i<3;i++)for(int j=0;j<D;j++)
        w[i*D+j]=std::clamp(w[i*D+j]+step*error[i]*z[j],-2.,2.);
}
struct Population {
    Ports w{},anchor{},reader{},sender{};
    W original{};
    Link relay[2]{},up[2]{},down[2]{};
    V edge(int i,int j,const V& x,bool wide) const {
        if(i<j)return read<3>(wide?up[i]:relay[i],x);
        if(wide)return read<3>(down[j],x);
        V y=emit<3>(relay[j],x);
        for(double& v:y)v=std::clamp(v,-2.1,2.1);
        return y;
    }
    V route(int i,int j,V x,bool wide)const{
        if(std::abs(i-j)==2){
            x=edge(i,1,x,wide);
            for(double& h:x)h=q(h,7,.3);
            i=1;
        }
        return edge(i,j,x,wide);
    }
    void infer(int i,int j,const V& x,const V& before,bool old,V* pred)const{
        V code=emit<2>(w[i],x);
        pred[Shared]=read<2>(w[j],code);
        pred[Old]=old&&j==0?read<2>(original,code):pred[Shared];
        pred[Anchor]=read<2>(anchor[j],emit<2>(anchor[i],x));
        pred[Free]=read<2>(reader[j],emit<2>(sender[i],x));
        pred[Relay]=route(i,j,x,false);
        pred[Wide]=route(i,j,x,true);
        pred[Stale]=read<2>(w[j],before);
        pred[Cut]=V{};
    }
    void update(int i,const V& a,const V& b,bool fixed){
        int j=i+1;
        auto paired=[&](Ports& u,bool freeze){
            V x=emit<2>(u[i],a),y=emit<2>(u[j],b);
            if(!freeze||i!=1)change<2>(u[i],minus(a,read<2>(u[i],y)),y);
            if(!freeze||j!=1)change<2>(u[j],minus(b,read<2>(u[j],x)),x);
        };
        paired(w,false);
        paired(anchor,fixed);
        V x=emit<2>(sender[i],a),y=emit<2>(sender[j],b);
        V ea=minus(a,read<2>(reader[i],y)),eb=minus(b,read<2>(reader[j],x));
        V ra=emit<2>(reader[i],ea),rb=emit<2>(reader[j],eb);
        change<2>(reader[i],ea,y);change<2>(reader[j],eb,x);
        // The emitting matrices store the transpose of the actual map.
        for(int k=0;k<3;k++)for(int h=0;h<2;h++){
            sender[i][k*2+h]=std::clamp(sender[i][k*2+h]+.16/(1+norm(a))*a[k]*rb[h],-2.,2.);
            sender[j][k*2+h]=std::clamp(sender[j][k*2+h]+.16/(1+norm(b))*b[k]*ra[h],-2.,2.);
        }
        V e1=minus(b,edge(i,j,a,false)),e2=minus(a,edge(j,i,b,false));
        for(int k=0;k<3;k++)for(int h=0;h<3;h++){
            double d=.08*(e1[k]*a[h]/(1+norm(a))+e2[h]*b[k]/(1+norm(b)));
            double& v=relay[i][k*3+h];
            v=std::clamp(v+d,-2.,2.);
        }
        change<3>(up[i],minus(b,edge(i,j,a,true)),a);
        change<3>(down[i],minus(a,edge(j,i,b,true)),b);
    }
    void save(double* p)const{
        for(auto u:{&w,&anchor,&reader,&sender})
            for(auto& v:*u)for(double x:v)*p++=x;
        for(auto u:{relay,up,down})for(int i=0;i<2;i++)for(double x:u[i])*p++=x;
        for(double x:original)*p++=x;
    }
};
}
extern "C" void run_ports(int n,int join,const double* init,const int* schedule,
 const double* pairs,const double* views,const int* slots,double* states,float* forecast,
 float* loss,signed char* codes){
    using namespace pm;
    Population net;
    for(int i=0;i<3;i++)for(int k=0;k<6;k++){
        net.w[i][k]=net.anchor[i][k]=net.reader[i][k]=init[i*6+k];
        net.sender[i][k]=init[18+i*6+k];
    }
    V prev[3]{};
    for(int t=0;t<n;t++){
        if(t==join)net.original=net.w[0];
        if(!(t%1024))net.save(states+(t/1024)*132);
        int side=schedule[t],s=slots[t];
        V a{},b{};
        std::copy_n(pairs+6*t,3,a.data());
        std::copy_n(pairs+6*t+3,3,b.data());
        for(int h=0;h<2;h++){
            int i=side+h,j=side+1-h;
            V pred[M];
            net.infer(i,j,h?b:a,prev[i],t>=join,pred);
            for(int m=0;m<M;m++)loss[(t*2+h)*M+m]=norm(minus(h?a:b,pred[m]))/3;
        }
        for(int i=0;i<3;i++){
            V x{};
            std::copy_n(views+9*t+3*i,3,x.data());
            if(s>=0)for(int d=0;d<6;d++)if(src[d]==i){
                V pred[M];
                net.infer(i,dst[d],x,prev[i],t>=join,pred);
                for(int m=0;m<M;m++)for(int k=0;k<3;k++)
                    forecast[((s*6+d)*M+m)*3+k]=pred[m][k];
            }
            prev[i]=emit<2>(net.w[i],x);
            if(s>=0)for(int h=0;h<2;h++)codes[(s*3+i)*2+h]=std::nearbyint(prev[i][h]/.1);
        }
        net.update(side,a,b,t>=join);
    }
    net.save(states+(n/1024)*132);
}
