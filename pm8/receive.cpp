// Separate the training measurement from the routes used in prediction.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
namespace Receive {
using std::array;
using std::vector;
// w0,w1,bias,input and output angles,v0,v1,r,m0,m1,M,d0,d1
using Param=array<double,13>;
using Lag=array<double,8>;
constexpr int B=32;
inline double sq(double x){return x*x;}
// Nearest minimum direction of a symmetric matrix with diagonal difference
// delta and twice the off-diagonal off. A direction is invariant modulo pi.
inline double turn(double old,double delta,double off){
    if(delta==0 && off==0)return old;
    return old+std::remainder(.5*std::atan2(-off,-delta)-old,std::acos(-1.));
}
// Sum the projected measurements outside this subtree.
struct Route {
    vector<double> outer,path;
    explicit Route(int n):outer(2*n),path(2*n){}
    void measure(int n,const vector<double>& v,const vector<double>& left,const vector<double>& right){
        outer[2*n-2]=0;path[2*n-2]=1;
        for(int i=n-2;i>=n/2;i--){
            int l=2*i,r=l+1;
            double a=i==n-2?1.:left[i],b=i==n-2?1.:right[i];
            path[l]=path[n+i]*a;path[r]=path[n+i]*b;
            outer[l]=outer[n+i]+path[r]*v[r];
            outer[r]=outer[n+i]+path[l]*v[l];
        }
    }
};
extern "C" double train118(int n,int nb,int mode,const double* data,const Param* init,
 Param* log,double* trace,double* predictions,double* cut,double* erased,double* charges){
    vector<Param> w(init,init+n),grad(n);
    vector<Lag> C(n),first(n),second(n);
    vector<double> scale(n),delta(n),norm(n);
    Route rx(n),ry(n);
    vector<double> x(2*n),y(2*n),p(2*n),q(2*n),zero(2*n),a(n),b(n),c(n),s(n),f(n);
    double worst=0;
    const int root=n-2,top=2*root;
    const bool memory=mode!=5, columns=mode<4, adapt=mode==0||mode==4||mode>=6;
    for(int block=0;block<nb;block++){
        for(int i=0;i<n;i++){
            a[i]=std::cos(w[i][3]);b[i]=std::sin(w[i][3]);
            c[i]=std::cos(w[i][4]);s[i]=std::sin(w[i][4]);
            norm[i]=std::sqrt(1-sq(w[i][7]));
            grad[i]={};if(block%16==0){first[i]=second[i]={};delta[i]=0;}
            log[block*n+i]=w[i];
        }
        for(int t=block*B;t<(block+1)*B;t++){
            std::copy_n(data+t*n,n,x.data());
            for(int i=0;i<n;i++){
                int j=std::min(i,root),l=2*j;
                if(i<root)x[n+i]=a[i]*x[l]+b[i]*x[l+1];
                const auto &u=w[i],&h=w[j];
                double now=u[0]*x[l]+u[1]*x[l+1]+u[2];
                f[i]=now+u[5]*h[8]+u[6]*h[9];
                if(i<root)zero[l]=now;
                else{
                    int k=i-root;
                    zero[top+k]=now;p[top+k]=f[i];
                    q[top+k]=u[k]*x[l+k]+u[2]+u[5+k]*h[8+k];
                }
            }
            for(int i=root-1;i>=0;i--){
                p[2*i]=c[i]*p[n+i]-s[i]*f[i];p[2*i+1]=s[i]*p[n+i]+c[i]*f[i];
                q[2*i]=c[i]*q[n+i]-s[i]*f[i];q[2*i+1]=s[i]*q[n+i]+c[i]*f[i];
                double detail=zero[2*i];
                zero[2*i]=c[i]*zero[n+i]-s[i]*detail;zero[2*i+1]=s[i]*zero[n+i]+c[i]*detail;
            }
            std::copy_n(p.data(),n,predictions+t*n);std::copy_n(q.data(),n,cut+t*n);
            std::copy_n(zero.data(),n,erased+t*n);
            std::copy_n(data+(t+1)*n,n,y.data());
            for(int i=0;i<root;i++)y[n+i]=c[i]*y[2*i]+s[i]*y[2*i+1];
            rx.measure(n,x,a,b);ry.measure(n,y,c,s);
            double cost=0,loss=0;
            for(int i=0;i<n;i++){
                loss+=sq(p[i]-y[i]);
                int j=std::min(i,root),l=2*j;
                auto &h=w[j];
                double target=i<root?c[i]*y[l+1]-s[i]*y[l]:y[top+i-root];
                double e=target-f[i];cost+=sq(e);charges[block*n+i]+=sq(e);
                grad[i][0]+=e*x[l];grad[i][1]+=e*x[l+1];grad[i][2]+=e;
                if(memory){
                    grad[i][5]+=e*h[8];grad[i][6]+=e*h[9];
                    delta[j]+=e*(w[i][5]*h[11]+w[i][6]*h[12]);
                }
                if(i==root)continue; // update shared root history after both outputs
                if(trace){
                    auto row=trace+(t*n+j)*7;
                    row[0]=rx.outer[n+j];row[1]=ry.outer[n+j];
                    for(int k=0;k<5;k++)row[2+k]=h[8+k];
                }
                if(i<root){
                    double future=ry.outer[n+i],past=rx.outer[n+i];
                    auto &m=t%512<256?first[i]:second[i];
                    for(int k=0;k<2;k++){
                        m[k]+=x[l+k]*future;
                        m[k+2]+=y[l+k]*past;
                        if(columns){m[k+4]+=h[8+k]*future;m[k+6]+=y[l+k]*h[10];}
                    }
                    if(columns)h[10]=h[7]*h[10]+norm[j]*past;
                }
                if(memory)for(int k=0;k<2;k++){
                    h[11+k]=h[8+k]+h[7]*h[11+k]-h[7]*x[l+k]/norm[j];
                    h[8+k]=h[7]*h[8+k]+norm[j]*x[l+k];
                }
            }
            worst=std::max(worst,std::abs(cost-loss)/(1+loss));
        }
        for(int i=0;i<n;i++){
            for(int j:{0,1,2,5,6})w[i][j]+=.12*std::clamp(grad[i][j]/B,-1.,1.);
            if(i>root || block%16!=15)continue;
            if(adapt){
                double g=delta[i]/512;
                scale[i]=.75*scale[i]+.25*g*g;
                w[i][7]=std::clamp(w[i][7]+.12*g/std::sqrt(scale[i]+1.e-8),-.95,.95);
            }
            if(i==root || mode>=6)continue;
            for(int side=0;side<2;side++){
                int j=2*side;double diag=0,off=0;
                for(int k=j;k<=j+4;k+=4){
                    double u=first[i][k]/256,v=first[i][k+1]/256;
                    double r=second[i][k]/256,h=second[i][k+1]/256;
                    diag+=u*r-v*h;off+=u*h+v*r;
                }
                C[i][j]=.75*C[i][j]+.25*diag;C[i][j+1]=.75*C[i][j+1]+.25*off;
                w[i][3+side]=turn(w[i][3+side],-C[i][j],-C[i][j+1]);
            }
        }
    }
    std::copy(w.begin(),w.end(),log+nb*n);return worst;
}
}
