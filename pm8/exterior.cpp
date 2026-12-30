// Separate the training measurement from the routes used in prediction.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
namespace Exterior {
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
struct Route {
    int n;
    vector<double> value,outer,path,weight,leaf,delay;
    explicit Route(int n):n(n),value(2*n),outer(2*n),path(2*n),weight(2*n),leaf(n),delay(n*64){}
    void set(int mode,int side,const Param* w,const double* truth,const double* signs){
        bool random=mode==0 || mode==3;
        for(int i=0;i<n;i++)leaf[i]=random?signs[i]:1.;
        for(int i=0;i<n-2;i++){
            double angle=mode==6?truth[2*i+side]:w[i][3+side];
            weight[2*i]=random?1.:std::cos(angle);
            weight[2*i+1]=random?1.:std::sin(angle);
        }
        weight[2*n-4]=weight[2*n-3]=1.;
    }
    void measure(const double* v,int t,bool shift){
        for(int i=0;i<n;i++)value[i]=leaf[i]*v[i];
        for(int i=0;i<n-2;i++)value[n+i]=weight[2*i]*value[2*i]+weight[2*i+1]*value[2*i+1];
        outer[2*n-2]=0;path[2*n-2]=1;
        for(int i=n-2;i>=n/2;i--){
            for(int j=2*i;j<=2*i+1;j++){
                outer[j]=outer[n+i]+path[n+i]*weight[j^1]*value[j^1];
                path[j]=path[n+i]*weight[j];
            }
        }
        if(shift)for(int i=0;i<n-2;i++)std::swap(outer[n+i],delay[(t%64)*n+i]);
    }
};
extern "C" double train116(int n,int nb,int mode,const double* data,const Param* init,
 const double* angles,const double* signs,Param* log,double* trace,double* predictions,double* cut,double* charges){
    vector<Param> w(init,init+n),grad(n);
    vector<Lag> C(n),first(n),second(n);
    Route rx(n),ry(n);
    const bool probe=mode<4 || mode==6;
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
            grad[i]={};if(block%16==0)first[i]=second[i]={};log[block*n+i]=w[i];
        }
        if(probe && block%16==0){
            const double* sign=signs+(mode==3?0:block/16*n);
            rx.set(mode,0,w.data(),angles+block*n*2,sign);
            ry.set(mode,1,w.data(),angles+block*n*2,sign);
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
            if(probe){
                rx.measure(x.data(),t,mode==2);
                ry.measure(y.data(),t,mode==2);
            }
            double cost=0,loss=0;
            for(int i=0;i<n;i++){
                loss+=sq(p[i]-y[i]);
                int l=i<root?2*i:top,r=l+1;
                double target;
                if(i<root){
                    y[n+i]=c[i]*y[l]+s[i]*y[r];
                    target=c[i]*y[r]-s[i]*y[l];
                    auto &m=t%512<256?first[i]:second[i];
                    if(probe){
                        double future=ry.outer[n+i],past=rx.outer[n+i];
                        m[0]+=x[l]*future;m[1]+=x[r]*future;
                        m[2]+=y[l]*past;m[3]+=y[r]*past;
                        if(trace){
                            trace[(t*n+i)*2]=past;
                            trace[(t*n+i)*2+1]=future;
                        }
                    }else if(mode==4){
                        m[0]+=y[l]*x[l];m[1]+=y[l]*x[r];
                        m[2]+=y[r]*x[l];m[3]+=y[r]*x[r];
                    }
                }else target=y[top+i-root];
                double e=target-f[i];cost+=sq(e);charges[block*n+i]+=sq(e);
                grad[i][0]+=e*x[l];grad[i][1]+=e*x[r];grad[i][2]+=e;
            }
            worst=std::max(worst,std::abs(cost-loss)/(1+loss));
        }
        for(int i=0;i<n;i++){
            for(int j=0;j<3;j++)w[i][j]+=.12*std::clamp(grad[i][j]/B,-1.,1.);
            if(i>=root || block%16!=15)continue;
            if(mode==4){
                for(int j=0;j<4;j++)C[i][j]=.75*C[i][j]+.25*(first[i][j]+second[i][j])/512;
                auto [u,v,r,h]=C[i];
                w[i][3]=turn(w[i][3],sq(u)+sq(r)-sq(v)-sq(h),2*(u*v+r*h));
                w[i][4]=turn(w[i][4],sq(u)+sq(v)-sq(r)-sq(h),2*(u*r+v*h));
            }else if(probe){
                // Only the diagonal difference and twice the off-diagonal
                // of each symmetric estimate affect its eigendirection.
                for(int side=0;side<2;side++){
                    int j=2*side;
                    double u=first[i][j]/256,v=first[i][j+1]/256;
                    double r=second[i][j]/256,h=second[i][j+1]/256;
                    C[i][j]=.75*C[i][j]+.25*(u*r-v*h);
                    C[i][j+1]=.75*C[i][j+1]+.25*(u*h+v*r);
                    w[i][3+side]=turn(w[i][3+side],-C[i][j],-C[i][j+1]);
                }
            }
        }
    }
    std::copy(w.begin(),w.end(),log+nb*n);return worst;
}
}
