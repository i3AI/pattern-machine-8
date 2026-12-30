// One local lag matrix. Use opposite sides of it for evidence and requests.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
namespace Complement {
using std::array;
using std::vector;
using Param=array<double,5>; // slopes, intercept, evidence angle, target angle
using Lag=array<double,4>;
constexpr int B=32;
inline double sq(double x){return x*x;}
// Nearest minimum direction of a symmetric matrix with diagonal difference
// delta and twice the off-diagonal off. A direction is invariant modulo pi.
inline double turn(double old,double delta,double off){
    if(delta==0 && off==0)return old;
    return old+std::remainder(.5*std::atan2(-off,-delta)-old,std::acos(-1.));
}
extern "C" double train115(int n,int nb,int mode,const double* data,const Param* init,
 const double* angles,Param* log,Lag* trace,double* predictions,double* cut,double* charges){
    vector<Param> w(init,init+n),grad(n);
    vector<Lag> C(n),M(n);
    vector<double> x(2*n),y(2*n),p(2*n),q(2*n),a(n),b(n),c(n),s(n),f(n);
    double worst=0;
    const int root=n-2,top=2*root;
    for(int block=0;block<nb;block++){
        for(int i=0;i<n;i++){
            if(mode==7 && i<root){
                w[i][3]=angles[2*(block*n+i)];
                w[i][4]=angles[2*(block*n+i)+1];
            }
            a[i]=std::cos(w[i][3]);b[i]=std::sin(w[i][3]);
            c[i]=std::cos(w[i][4]);s[i]=std::sin(w[i][4]);
            grad[i]={};M[i]={};log[block*n+i]=w[i];
        }
        for(int t=block*B;t<(block+1)*B;t++){
            std::copy_n(data+t*n,n,x.data());
            for(int i=0;i<root;i++){
                int l=2*i,r=l+1;
                x[n+i]=a[i]*x[l]+b[i]*x[r];
                f[i]=w[i][0]*x[l]+w[i][1]*x[r]+w[i][2];
            }
            for(int k=0;k<2;k++){
                int i=root+k;
                p[top+k]=f[i]=w[i][0]*x[top]+w[i][1]*x[top+1]+w[i][2];
                q[top+k]=w[i][k]*x[top+k]+w[i][2];
            }
            for(int i=root-1;i>=0;i--){
                p[2*i]=c[i]*p[n+i]-s[i]*f[i];p[2*i+1]=s[i]*p[n+i]+c[i]*f[i];
                q[2*i]=c[i]*q[n+i]-s[i]*f[i];q[2*i+1]=s[i]*q[n+i]+c[i]*f[i];
            }
            std::copy_n(p.data(),n,predictions+t*n);
            std::copy_n(q.data(),n,cut+t*n);
            // Only here can the next outcome become available.
            std::copy_n(data+(t+1)*n,n,y.data());
            double cost=0,loss=0;
            for(int i=0;i<n;i++){
                loss+=sq(p[i]-y[i]);
                int l=i<root?2*i:top,r=l+1;
                double target;
                if(i<root){
                    y[n+i]=c[i]*y[l]+s[i]*y[r];
                    target=c[i]*y[r]-s[i]*y[l];
                    if(mode<4){
                        M[i][0]+=y[l]*x[l];M[i][1]+=y[l]*x[r];
                        M[i][2]+=y[r]*x[l];M[i][3]+=y[r]*x[r];
                    }
                }else target=y[top+i-root];
                double e=target-f[i];cost+=sq(e);charges[block*n+i]+=sq(e);
                grad[i][0]+=e*x[l];grad[i][1]+=e*x[r];grad[i][2]+=e;
                if(mode==4 && i<root)grad[i][3]+=e*y[n+i];
            }
            worst=std::max(worst,std::abs(cost-loss)/(1+loss));
        }
        for(int i=0;i<n;i++){
            for(int j=0;j<3;j++)w[i][j]+=.12*std::clamp(grad[i][j]/B,-1.,1.);
            if(i>=root)continue;
            if(mode==4){
                w[i][3]+=.12*std::clamp(grad[i][3]/B,-1.,1.);
                w[i][4]=w[i][3];
            }
            if(mode>=4)continue;
            for(int j=0;j<4;j++)C[i][j]=.88*C[i][j]+.12*(M[i][j]/B);
            if(trace)trace[block*n+i]=C[i];
            auto [u,v,r,h]=C[i];
            double di=sq(u)+sq(r)-sq(v)-sq(h),oi=2*(u*v+r*h);
            double dout=sq(u)+sq(v)-sq(r)-sq(h),oo=2*(u*r+v*h);
            if(mode==3)w[i][3]=w[i][4]=turn(w[i][3],di+dout,oi+oo);
            else{
                w[i][3]=turn(w[i][3],di,oi);
                w[i][4]=turn(w[i][4],dout,oo);
                if(mode==1)w[i][4]=w[i][3];
                if(mode==2)w[i][3]=w[i][4];
            }
        }
    }
    std::copy(w.begin(),w.end(),log+nb*n);return worst;
}
}
