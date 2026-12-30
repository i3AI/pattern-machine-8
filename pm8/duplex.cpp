// 129. Same prediction and selection as 127/128. Only measurement for learning changes.
#include "plane.cpp"
namespace Duplex {
using namespace Plane;
using Stat=array<double,2>;
using Down=array<Vec,4>;
struct View {
    vector<Vec> ext;
    const Down *frame;
    int k;
    View(int root,const Down* F,int k):ext(root+1),frame(F),k(k){}
    void measure(int n,int root,const vector<double>& v){
        for(int i=root-1;i>=0;i--){
            int j=n+2*(i^1),p=j/4;
            for(int u=0;u<2;u++){
                ext[i][u]=v[j+u];
                ext[i][2+u]=p==root?0:dot(frame[p][k+u],ext[p].data());
            }
        }
    }
};
struct Tree {
    int n,ns,root,top,dim;
    const Map* T;
    Row* weights;
    Stat* estimate;
    double* history;
    Vec* previous;
    Moments* moment;
    View X,Y;
    vector<double> x,y,res,base,f,c,p,g;
    vector<Row> grad;
    vector<Stat> stat;
    double worst=0;
    Tree(int n,const Map* T,Row* w,Stat* e,double* h,Vec* v,Moments* m,const Down* R):
        n(n),ns(n/2-1),root(ns-1),top(root*4),dim(4*ns),T(T),weights(w),estimate(e),history(h),
        previous(v),moment(m),X(root,R,0),Y(root,R,2),x(dim),y(dim),res(dim),base(dim),f(dim+4),
        c(dim+4),p(dim),g(ns+1),grad(dim+4),stat(ns+1){}
    void predict(int t,const double* data){
        if(t%32==0){
            std::fill(grad.begin(),grad.end(),Row{});
            std::fill(stat.begin(),stat.end(),Stat{});
            for(int i=0;i<=ns;i++)g[i]=estimate[i][1]>0?std::clamp(estimate[i][0]/estimate[i][1],0.,1.):0.;
        }
        std::copy_n(data,n,x.begin());
        for(int i=0;i<root;i++)for(int k=0;k<2;k++)
            x[n+2*i+k]=dot(T[i][k],x.data()+4*i);
        for(int i=0;i<=ns;i++)for(int a=0;a<4;a++){
            int l=4*std::min(i,root),j=4*i+a;
            f[j]=weights[j][8];
            for(int k=0;k<4;k++)f[j]+=weights[j][k]*x[l+k]+weights[j][4+k]*history[l+k];
            c[j]=g[i]*f[j];
        }

        for(int k=0;k<4;k++)p[top+k]=c[top+k];
        for(int i=root-1;i>=0;i--)for(int k=0;k<4;k++){
            int j=4*i+k,u=n+2*i;
            p[j]=c[j]+T[i][2][k]*p[u]+T[i][3][k]*p[u+1];
        }
    }
    void observe(int t,const double* label){
        std::copy_n(label,n,y.begin());
        for(int i=0;i<ns;i++){
            for(int k=0;k<4;k++){
                int j=4*i+k;res[j]=y[j]-c[j];
                if(j<n)base[j]=res[j];
            }
            if(i<root)for(int k=0;k<2;k++){
                y[n+2*i+k]=dot(T[i][2+k],res.data()+4*i);
                base[n+2*i+k]=dot(T[i][2+k],base.data()+4*i);
            }
        }
        double actual=0,total=0;
        for(int k=0;k<n;k++)actual+=sq(y[k])-sq(y[k]-p[k]);
        for(int i=0;i<=ns;i++)for(int k=0;k<4;k++){
            int l=4*std::min(i,root),j=4*i+k;
            double target=i==ns?base[top+k]:y[j],e=target-f[j];
            stat[i][0]+=f[j]*target;stat[i][1]+=sq(f[j]);
            if(i<ns)total+=2*c[j]*target-sq(c[j]);
            for(int u=0;u<4;u++){
                grad[j][u]+=e*x[l+u];grad[j][4+u]+=e*history[l+u];
            }
            grad[j][8]+=e;
        }
        worst=std::max(worst,std::abs(total-actual)/(1+std::abs(actual)));
        X.measure(n,root,x);Y.measure(n,root,y);
        for(int i=0;i<root;i++){
            auto &m=moment[(t/256)*root+i];
            for(int k=0;k<4;k++){
                int j=4*i+k;
                for(int u=0;u<4;u++){
                    m[0][k][u]+=x[j]*Y.ext[i][u];m[0][k][4+u]+=history[j]*Y.ext[i][u];
                    m[1][k][u]+=res[j]*X.ext[i][u];m[1][k][4+u]+=res[j]*previous[i][u];
                }
            }
            previous[i]=X.ext[i];
        }

        std::copy_n(x.begin(),dim,history);
        if(t%32==31){
            for(int j=0;j<dim+4;j++)for(int k=0;k<9;k++)
                weights[j][k]+=.12*std::clamp(grad[j][k]/32,-1.,1.);
            for(int i=0;i<=ns;i++)for(int k=0;k<2;k++)
                estimate[i][k]=.75*estimate[i][k]+stat[i][k]/128;
        }
    }
};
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
extern "C" double duplex129(int n,int method,const double* data,const double* coin,
    const Map* A,Row* weights,Stat* e,double* history,Vec* v,Moments* moment,
    double* state,double* records,const double* wire,Mat4* trace,const Down* R){
    Tree P(n,A,weights,e,history,v,moment,R);Credit C(P);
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
