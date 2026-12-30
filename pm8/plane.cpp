// 120. One call per stationary 512-tick frame. Bottom-up storage.
// Four inputs occupy positions 4i..4i+3. Emissions occupy n+2i..n+2i+1.
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>

namespace Plane {
using std::vector;
using std::array;
using Vec=array<double,4>;
using Map=array<Vec,6>;  // A, B, D
using Row=array<double,9>;
using Path=array<array<double,2>,4>;
using Moments=array<array<array<double,8>,4>,2>;

double dot(const Vec& v,const double* x){
    return v[0]*x[0]+v[1]*x[1]+v[2]*x[2]+v[3]*x[3];
}
double sq(double x){return x*x;}
struct Route {
    vector<Path> path;
    vector<Vec> ext;
    Route(int root,const Map* frame,int k):path(root),ext(root+1){
        for(int i=root-1;i>=0;i--){
            int parent=root/2+1+i/2; // parent=(n+2*i)/4
            int t=2*(i%2);
            if(parent==root){path[i][t][0]=1;path[i][t+1][1]=1;}
            else for(int a=0;a<4;a++)for(int b=0;b<2;b++)
                path[i][a][b]=path[parent][a][0]*frame[parent][k][t+b]+path[parent][a][1]*frame[parent][k+1][t+b];
        }
    }
    void measure(int n,int root,const vector<double>& v){
        for(int i=root-1;i>=0;i--){
            int sibling=i^1, j=n+2*sibling;
            for(int a=0;a<4;a++)
                ext[i][a]=ext[j/4][a]+path[sibling][a][0]*v[j]+path[sibling][a][1]*v[j+1];
        }
    }
};
void descend(int n,int root,const Map* frame,const vector<double>& detail,vector<double>& p){
    for(int i=root-1;i>=0;i--){
        const auto& w=frame[i];
        for(int k=0;k<4;k++)
            p[4*i+k]=p[n+2*i]*w[2][k]+p[n+2*i+1]*w[3][k]+detail[2*i]*w[4][k]+detail[2*i+1]*w[5][k];
    }
}
extern "C" double plane120(int n,const double* raw,const int* order,const Map* frame,Row* W,
 double* last,Vec* prev,Row* log,double* p0,double* q0,double* rot,double* comp,
 double* charges,Moments* M,double* trace){
    const int root=n/2-2,top=4*root;
    vector<Row> grad(n);
    vector<double> x(2*n),y(2*n),p(2*n),q(2*n),z(2*n),u(2*n),f(n);
    Route X(root,frame,0),Y(root,frame,2);
    double worst=0;
    for(int t=0;t<512;t++){
        if(t%32==0){
            std::copy_n(W,n,log+(t/32)*n);
            std::fill(grad.begin(),grad.end(),Row{});
        }
        for(int i=0;i<n;i++)x[i]=raw[t*n+order[i]];
        for(int i=0;i<root;i++)for(int k=0;k<2;k++)
            x[n+2*i+k]=dot(frame[i][k],x.data()+4*i);
        for(int i=0;i<n;i++){
            int l=4*std::min(i/2,root);
            f[i]=W[i][8];
            for(int k=0;k<4;k++)f[i]+=W[i][k]*x[l+k]+W[i][4+k]*last[l+k];
        }
        for(int k=0;k<4;k++){
            int i=n-4+k;p[top+k]=f[i];q[top+k]=0;
            if(!t){
                const double a=-x[top+1],b=x[top];
                z[top+k]=W[i][8]+W[i][0]*a+W[i][1]*b;
                u[top+k]=W[i][8]-W[i][1]*a+W[i][0]*b;
                for(int j=0;j<4;j++){
                    double other=W[i][j+4]*last[top+j]+(j>=2?W[i][j]*x[top+j]:0.);
                    z[top+k]+=other;u[top+k]+=other;
                }
            }
        }
        descend(n,root,frame,f,p);descend(n,root,frame,f,q);
        if(!t){descend(n,root,frame,f,z);descend(n,root,frame,f,u);}
        for(int i=0;i<n;i++){
            p0[t*n+order[i]]=p[i];q0[t*n+order[i]]=q[i];
            if(!t){rot[order[i]]=z[i];comp[order[i]]=u[i];}
        }
        for(int i=0;i<n;i++)y[i]=raw[(t+1)*n+order[i]];
        for(int i=0;i<root;i++)for(int k=0;k<2;k++)
            y[n+2*i+k]=dot(frame[i][2+k],y.data()+4*i);
        double loss=0,charge=0;
        for(int i=0;i<n;i++){
            int j=std::min(i/2,root),l=4*j;
            double target=j<root?dot(frame[j][4+i%2],y.data()+l):y[top+i-n+4];
            double e=target-f[i];
            loss+=sq(y[i]-p[i]);charge+=sq(e);charges[(t/32)*n+i]+=sq(e);
            for(int k=0;k<4;k++){
                grad[i][k]+=e*x[l+k];grad[i][k+4]+=e*last[l+k];
            }
            grad[i][8]+=e;
        }
        worst=std::max(worst,std::abs(loss-charge)/(1+loss));
        X.measure(n,root,x);Y.measure(n,root,y);
        for(int i=0;i<root;i++){
            auto &r=M[(t/256)*root+i];
            for(int k=0;k<4;k++){
                if(trace){
                    double* ptr=trace+(t*root+i)*8;
                    ptr[k]=X.ext[i][k];ptr[4+k]=Y.ext[i][k];
                }
                int l=4*i+k;
                for(int j=0;j<4;j++){
                    r[0][k][j]+=x[l]*Y.ext[i][j];r[0][k][j+4]+=last[l]*Y.ext[i][j];
                    r[1][k][j]+=y[l]*X.ext[i][j];r[1][k][j+4]+=y[l]*prev[i][j];
                }
            }
            prev[i]=X.ext[i];
        }
        std::copy_n(x.begin(),top+4,last);
        if(t%32==31)for(int i=0;i<n;i++)for(int j=0;j<9;j++)
            W[i][j]+=.12*std::clamp(grad[i][j]/32,-1.,1.);
    }
    return worst;
}
}
