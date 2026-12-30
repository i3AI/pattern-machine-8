// Experiment 119. A site's two inputs are addresses in the preceding layer.
// 118 Short is the forecasting rule. Only these addresses can change here.
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <numeric>
namespace Share {
using std::array;
using std::vector;
using Row=array<double,8>; // two current weights, bias, two angles, two lag weights, unused
using Marks=array<double,8>;
inline double sq(double x){return x*x;}
inline double turn(double old,double diag,double off){
    if(diag==0 && off==0)return old;
    return old+std::remainder(.5*std::atan2(off,diag)-old,std::acos(-1.));
}
double lost(const Marks &a,const Marks &b){
    double loss=0;
    for(int k:{0,4}){
        double u=0,v=0,w=0;
        for(int j=k;j<k+4;j++){
            u+=a[j]*a[j];v+=b[j]*b[j];w+=a[j]*b[j];
        }
        loss+=.5*(u+v-std::hypot(u-v,2*w));
    }
    return loss;
}
extern "C" int choose119(const Marks* v,double* loss){
    loss[0]=lost(v[0],v[1])+lost(v[2],v[3]);
    loss[1]=lost(v[0],v[2])+lost(v[1],v[3]);
    loss[2]=lost(v[0],v[3])+lost(v[1],v[2]);
    // Identical rank-one partitions can differ by round-off in the subtraction.
    double scale=0;for(int j=0;j<4;j++)for(double x:v[j])scale+=sq(x);
    double best=*std::min_element(loss,loss+3);
    for(int j=0;j<3;j++)if(loss[j]-best<=1.e-12*scale)loss[j]=best;
    for(int i:{1,2})if(loss[i]<loss[0] && loss[i]<loss[3-i])return i;
    return 0;
}
extern "C" double train119(int n,int ne,int mode,const double* data,const Row* init,
 const double *truth,const int *schedule,int *links,Row* logs,Row* sampled,const int* capture,
 double* p0,double* q0,double* charges,double* tests){
    constexpr int B=32;
    const int root=n-2,top=2*root;
    vector<int> slot(2*n),after(2*n);
    std::iota(slot.begin(),slot.end(),0);
    vector<Row> w(init,init+n),grad(n);
    vector<Marks> C(n),F(n),G(n),U(2*n),V(2*n);
    vector<double> x(2*n),y(2*n),p(2*n),q(2*n),eX(2*n),eY(2*n),hX(2*n),hY(2*n),
      lastX(2*n),lastY(2*n),oldOuter(n),a(n),b(n),c(n),s(n),f(n);
    double worst=0.;
    for(int epoch=0;epoch<ne;epoch++){
        if(mode==5)std::copy_n(schedule+epoch*n,n,slot.begin());
        std::copy_n(slot.begin(),2*n,links+epoch*2*n);
        std::copy(w.begin(),w.end(),logs+epoch*n);
        for(int i=0;i<n;i++){
            a[i]=std::cos(w[i][3]);b[i]=std::sin(w[i][3]);
            c[i]=std::cos(w[i][4]);s[i]=std::sin(w[i][4]);
            F[i]=G[i]={};
        }
        std::fill(U.begin(),U.end(),Marks{});
        std::fill(V.begin(),V.end(),Marks{});
        for(int block=16*epoch;block<16*(epoch+1);block++){
            if(capture[block]>=0)std::copy(w.begin(),w.end(),sampled+capture[block]*n);
            std::fill(grad.begin(),grad.end(),Row{});
            for(int t=block*B;t<(block+1)*B;t++){
                std::copy_n(data+t*n,n,x.begin());
                for(int i=0;i<n;i++){
                    int j=std::min(i,root),l=slot[2*j],r=slot[2*j+1];
                    if(i<root)x[n+i]=a[i]*x[l]+b[i]*x[r];
                    const auto &u=w[i];
                    f[i]=u[0]*x[l]+u[1]*x[r]+u[2]+u[5]*lastX[l]+u[6]*lastX[r];
                    if(i>=root){
                        int k=i-root,idx=top+k;
                        p[idx]=f[i];q[idx]=u[k]*x[idx]+u[2]+u[5+k]*lastX[idx];
                    }
                }
                for(int i=root-1;i>=0;i--){
                    int l=slot[2*i],r=slot[2*i+1];
                    p[l]=c[i]*p[n+i]-s[i]*f[i];p[r]=s[i]*p[n+i]+c[i]*f[i];
                    q[l]=c[i]*q[n+i]-s[i]*f[i];q[r]=s[i]*q[n+i]+c[i]*f[i];
                }
                std::copy_n(p.begin(),n,p0+t*n);std::copy_n(q.begin(),n,q0+t*n);
                std::copy_n(data+(t+1)*n,n,y.begin());
                for(int i=0;i<root;i++)y[n+i]=c[i]*y[slot[2*i]]+s[i]*y[slot[2*i+1]];
                hX[n+root]=hY[n+root]=1.;
                for(int i=root;i>=n/2;i--){
                    int l=slot[2*i],r=slot[2*i+1];
                    hX[l]=hX[n+i]*(i==root?1.:a[i]);hX[r]=hX[n+i]*(i==root?1.:b[i]);
                    hY[l]=hY[n+i]*(i==root?1.:c[i]);hY[r]=hY[n+i]*(i==root?1.:s[i]);
                    eX[l]=eX[n+i]+hX[r]*x[r];eX[r]=eX[n+i]+hX[l]*x[l];
                    eY[l]=eY[n+i]+hY[r]*y[r];eY[r]=eY[n+i]+hY[l]*y[l];
                }
                double cost=0,loss=0;
                for(int i=0;i<n;i++){
                    loss+=sq(p[i]-y[i]);
                    int j=std::min(i,root),l=slot[2*j],r=slot[2*j+1];
                    double target=i<root?c[i]*y[r]-s[i]*y[l]:y[top+i-root];
                    double e=target-f[i];cost+=sq(e);charges[block*n+i]+=sq(e);
                    grad[i][0]+=e*x[l];grad[i][1]+=e*x[r];grad[i][2]+=e;
                    grad[i][5]+=e*lastX[l];grad[i][6]+=e*lastX[r];
                    if(i>=root)continue;
                    auto &m=t%512<256?F[i]:G[i];
                    for(int k=0;k<2;k++){
                        int u=slot[2*i+k];
                        m[k]+=x[u]*eY[n+i];m[k+2]+=y[u]*eX[n+i];
                        m[k+4]+=lastX[u]*eY[n+i];m[k+6]+=y[u]*oldOuter[i];
                    }
                    oldOuter[i]=eX[n+i];
                }
                if(mode==0 || mode==3){
                    auto &marks=t%512<256?U:V;
                    for(int u=0;u<top;u++)for(int k=0;k<2;k++){
                        int h=top+k;
                        double xx=mode==0?y[h]:x[h],yy=mode==0?x[h]:y[h];
                        marks[u][k]+=x[u]*xx;marks[u][k+2]+=lastX[u]*xx;
                        marks[u][k+4]+=y[u]*yy;marks[u][k+6]+=y[u]*(mode==0?lastX[h]:lastY[h]);
                    }
                }
                lastX=x;lastY=y;
                worst=std::max(worst,std::abs(cost-loss)/(1+loss));
            }
            for(int i=0;i<n;i++)for(int k:{0,1,2,5,6})w[i][k]+=.12*std::clamp(grad[i][k]/B,-1.,1.);
        }
        if(mode==4){
            for(int u=0;u<n;u++)for(int k=0;k<4;k++)U[u][k%2+4*(k/2)]=truth[(4*epoch+k)*n+u];
            for(int i=0;i<root;i++)for(int k:{0,1,4,5}){
                U[n+i][k]=(k<4?a[i]:c[i])*U[slot[2*i]][k]+(k<4?b[i]:s[i])*U[slot[2*i+1]][k];
            }
            V=U;
        }
        after=slot;
        for(int i=n/2;i<=root;i++){
            int l=2*(slot[2*i]-n),r=2*(slot[2*i+1]-n),action=0;
            if(mode==2)action=schedule[epoch*n+i];
            if(mode==0||mode==3||mode==4){
                int winner[2];
                for(int k=0;k<2;k++){
                    const auto &m=k?V:U;
                    Marks local[4]={m[slot[l]],m[slot[l+1]],m[slot[r]],m[slot[r+1]]};
                    winner[k]=choose119(local,tests+((epoch*n+i)*2+k)*3);
                }
                if(winner[0]==winner[1])action=winner[0];
            }
            if(action)std::swap(after[l+1],after[r+action-1]);
        }
        for(int i=0;i<root;i++)for(int side=0;side<2;side++){
            int j=2*side;double diag=0,off=0;
            for(int k=j;k<=j+4;k+=4){
                double u=F[i][k]/256,v=F[i][k+1]/256;
                double r=G[i][k]/256,h=G[i][k+1]/256;
                diag+=u*r-v*h;off+=u*h+v*r;
            }
            C[i][j]=.75*C[i][j]+.25*diag;C[i][j+1]=.75*C[i][j+1]+.25*off;
            w[i][3+side]=turn(w[i][3+side],C[i][j],C[i][j+1]);
        }
        slot.swap(after);
    }
    std::copy_n(slot.begin(),2*n,links+ne*2*n);
    std::copy(w.begin(),w.end(),logs+ne*n);
    return worst;
}
}
