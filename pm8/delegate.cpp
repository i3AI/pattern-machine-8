// One output stays here. The other becomes its parent's observation.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
namespace Delegate {
using std::array;
using std::vector;
using Param=array<double,4>;
constexpr int B=32;
inline double sq(double x){return x*x;}
extern "C" double train114(int n,int nb,int mode,const double* data,const Param* init,
 const double* angles,Param* log,Param* updates,double* predictions,double* cut,double* charges){
    vector<Param> w(init,init+n),grad(n);
    vector<double> x(2*n),y(2*n),p(2*n),q(2*n),g(2*n),c(n),s(n),d(n),D(n),f(n),e(n),lag(n),der(n);
    double worst=0;
    const int root=n-2,top=2*root;
    for(int b=0;b<nb;b++){
        for(int i=0;i<n;i++){
            if(mode==7 && i<root)w[i][3]=angles[b*n+i];
            c[i]=std::cos(w[i][3]);s[i]=std::sin(w[i][3]);
            grad[i]={};lag[i]=der[i]=0;
            log[b*n+i]=w[i];
        }
        for(int t=b*B;t<(b+1)*B;t++){
            std::copy_n(data+t*n,n,x.data());
            // Collect evidence, then synthesize a forecast before scoring.
            for(int i=0;i<root;i++){
                int l=2*i,r=l+1;
                x[n+i]=c[i]*x[l]+s[i]*x[r];
                d[i]=c[i]*x[r]-s[i]*x[l];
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
            std::copy_n(data+(t+1)*n,n,y.data());
            double cost=0,loss=0;
            for(int i=0;i<n;i++){
                loss+=sq(p[i]-y[i]);
                int l=i<root?2*i:top,r=l+1;
                if(i<root){
                    y[n+i]=c[i]*y[l]+s[i]*y[r];
                    D[i]=c[i]*y[r]-s[i]*y[l];
                }else D[i]=y[top+i-root];
                e[i]=D[i]-f[i];cost+=sq(e[i]);charges[b*n+i]+=sq(e[i]);
                grad[i][0]+=e[i]*x[l];grad[i][1]+=e[i]*x[r];grad[i][2]+=e[i];
            }
            worst=std::max(worst,std::abs(cost-loss)/(1+loss));
            for(int k=0;k<2;k++)g[top+k]=w[root][k]*e[root]+w[root+1][k]*e[root+1];
            for(int i=root-1;i>=0;i--){
                double h=g[n+i],target=p[n+i]*D[i]-f[i]*y[n+i],input=h*d[i];
                if(mode==0)grad[i][3]+=target+input;
                if(mode==1)grad[i][3]+=target;
                if(mode==2)grad[i][3]+=input;
                if(mode==3)grad[i][3]+=e[i]*y[n+i];
                if(mode==4){lag[i]+=d[i]*D[i];der[i]-=x[n+i]*D[i]+d[i]*y[n+i];}
                g[2*i]=e[i]*w[i][0]+h*c[i];g[2*i+1]=e[i]*w[i][1]+h*s[i];
            }
        }
        for(int i=0;i<n;i++){
            if(mode==4)grad[i][3]=lag[i]*der[i]/B;
            for(int k=0;k<4;k++){
                double v=grad[i][k]/B;w[i][k]+=.12*std::clamp(v,-1.,1.);
                if(updates)updates[b*n+i][k]=v;
            }
        }
    }
    std::copy(w.begin(),w.end(),log+nb*n);return worst;
}
}
