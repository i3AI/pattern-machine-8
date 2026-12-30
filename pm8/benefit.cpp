// One 122 predictor, with 128's admission rule. See experiments/128/DESIGN.md.
#include "attend.cpp"
namespace Benefit {
using namespace Attention;
using Mat4=array<Vec,4>;
struct Credit {
    Tree &P;
    int n;
    vector<Mat4> W,D,G;
    vector<double> b,h;
    Credit(Tree &p):P(p),n(p.n),W(p.ns),D(p.ns),G(p.ns),b(p.dim),h(p.dim){}
    void blocks(Mat4 *trace){
        for(int i=P.root;i>=0;i--){
            auto &w=W[i],&d=D[i],&g=G[i];
            int parent=n/4+i/2,k=2*(i%2);
            Mat4 C{};
            for(int a=0;a<4;a++)for(int j=0;j<4;j++){
                w[a][j]=P.g[i]*P.weights[4*i+a][j];
                if(i<P.root)for(int u=0;u<2;u++)for(int v=0;v<2;v++)
                    C[a][j]+=P.T[i][2+u][a]*D[parent][k+u][k+v]*P.T[i][v][j];
                d[a][j]=w[a][j]+C[a][j];
            }
            for(int a=0;a<4;a++)for(int j=a;j<4;j++){
                double s=0;
                for(int v=0;v<4;v++)s+=w[v][a]*d[v][j]+C[v][a]*w[v][j];
                if(i<P.root)for(int u=0;u<2;u++)for(int v=0;v<2;v++)
                    s+=P.T[i][u][a]*G[parent][k+u][k+v]*P.T[i][v][j];
                g[a][j]=g[j][a]=s;
            }
            if(trace){
                trace[3*i]=w;trace[3*i+1]=d;trace[3*i+2]=g;
            }
        }
    }
    void backward(){
        for(int i=0;i<P.root;i++)for(int k=0;k<2;k++)
            b[n+2*i+k]=dot(P.T[i][k+2],b.data()+4*i);
        for(int i=P.root;i>=0;i--)for(int j=0;j<4;j++){
            double s=0;
            for(int v=0;v<4;v++)s+=W[i][v][j]*b[4*i+v];
            if(i<P.root)for(int v=0;v<2;v++)s+=P.T[i][v][j]*h[n+2*i+v];
            h[4*i+j]=s;
        }
    }
};
extern "C" double benefit128(int n,int method,const double* data,const double* coin,
    const Map* A,Row* weights,Stat* e,double* history,Vec* v,Moments* moment,
    double* state,double* records,const double* wire,Mat4* trace){
    Tree P(n,A,weights,e,history,v,moment);Credit C(P);
    double *x=state,*value=x+n,*delta=value+n,*pending=delta+n;
    bool learn=method<=6 && method!=1;
    for(int t=0;t<512;t++){
        double *r=records+10*n*t,*f=r+n,*bid=f+n,*mask=bid+n,*raw=mask+n;
        double *slope=raw+n,*strength=slope+n,*inside=strength+n,*prev=inside+n,*active=prev+n;
        std::copy_n(x,n,r);P.predict(t,x);
        if(learn && t%32==0)C.blocks(trace?trace+(t/32)*3*P.ns:nullptr);
        for(int i=0;i<n;i++){
            f[i]=std::clamp(P.p[i],-1.,1.);raw[i]=P.p[i];
            bid[i]=method==10?wire[i]:value[method==6?i^1:i];
        }
        for(int i=0;i<n;i+=2){
            double p=bid[i]==bid[i+1]?.5:(bid[i]>bid[i+1]?.75:.25);
            mask[i]=coin[t*n/2+i/2]<p;mask[i+1]=1-mask[i];
            for(int j=i;j<i+2;j++){
                x[j]=mask[j]?data[t*n+j]:f[j];
                C.b[j]=mask[j]?(x[j]-raw[j])/(j==i?p:1-p):0;
            }
        }
        if(learn)C.backward();
        for(int i=0;i<n;i++){
            prev[i]=delta[i];active[i]=pending[i];
            if(learn){
                int a=i/4,j=i%4;
                double local=0,length=0;
                for(int k=0;k<4;k++){
                    double y=C.D[a][k][j];
                    local+=y*C.b[4*a+k];length+=y*y;
                }
                slope[i]=2*delta[i]*(C.h[i]-local);
                strength[i]=sq(delta[i])*std::max(0.,C.G[a][j][j]-length);
                inside[i]=2*delta[i]*local+sq(delta[i])*length;
                double credit=slope[i]+strength[i];
                if(method==2)credit=strength[i];
                if(method==3)credit=slope[i];
                if(method==4)credit+=inside[i];
                if(method==5)credit=inside[i];
                if(pending[i])value[i]+=(credit-value[i])/32;
            }else slope[i]=strength[i]=inside[i]=0;
            delta[i]=x[i]-f[i];pending[i]=mask[i];
            if(method==7 && mask[i])value[i]+=(sq(delta[i])-value[i])/32;
        }
        P.observe(t,x);
    }
    return P.worst;
}
}
