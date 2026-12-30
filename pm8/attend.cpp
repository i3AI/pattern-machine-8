// Two instances of the 122 computation with acquisition between prediction and teaching.
// The first forecasts readings. The second forecasts the cost of going without a reading.
#include "plane.cpp"
namespace Attention {
using namespace Plane;
using Stat=array<double,2>;
struct Tree {
    int n,ns,root,top,dim;
    const Map* T;
    Row* weights;
    Stat* estimate;
    double* history;
    Vec* previous;
    Moments* moment;
    Route X,Y;
    vector<double> x,y,res,base,f,c,p,g;
    vector<Row> grad;
    vector<Stat> stat;
    double worst=0;
    Tree(int n,const Map* T,Row* w,Stat* e,double* h,Vec* v,Moments* m):
        n(n),ns(n/2-1),root(ns-1),top(root*4),dim(4*ns),T(T),weights(w),estimate(e),history(h),
        previous(v),moment(m),X(root,T,0),Y(root,T,2),x(dim),y(dim),res(dim),base(dim),f(dim+4),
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
extern "C" double attend127(int n,int method,const double* data,const double* coin,
    const Map* A,Row* w1,Stat* e1,double* h1,Vec* v1,Moments* m1,
    const Map* B,Row* w2,Stat* e2,double* h2,Vec* v2,Moments* m2,
    double* state,double* records){
    Tree P(n,A,w1,e1,h1,v1,m1),R(n,B,w2,e2,h2,v2,m2);
    double *x=state,*z=x+n,*slow=z+n,*slope=slow+n,*avg=slope+n;
    bool second=method==0 || (method>=4 && method<=7) || method==9;
    for(int t=0;t<512;t++){
        auto input=records+t*9*n, errin=input+n, f=errin+n, bid=f+n, seen=bid+n;
        auto low=seen+n, raw=low+n, risk=raw+n, cost=risk+n;
        std::copy_n(x,n,input);std::copy_n(z,n,errin);
        P.predict(t,x);
        if(second)R.predict(t,method==9?x:z);
        for(int i=0;i<n;i++){
            f[i]=std::clamp(P.p[i],-1.,1.);
            raw[i]=P.p[i];
            low[i]=std::clamp(R.c[i],0.,1.);
            risk[i]=R.p[i];
            double s=second?R.p[i]:slow[i];
            if(method==4)s=low[i];
            if(method==6)s=R.p[i^1];
            if(method==8)s+=slope[i]*avg[0];
            bid[i]=std::clamp(s,0.,1.);
        }
        for(int i=0;i<n;i+=2){
            double p=bid[i]==bid[i+1]?.5:(bid[i]>bid[i+1]?.75:.25);
            seen[i]=coin[t*n/2+i/2]<p;
            seen[i+1]=1-seen[i];
        }
        // The only access to physical observations is in the chosen branch.
        double sum=0;
        for(int i=0;i<n;i++){
            if(seen[i]){
                x[i]=data[t*n+i];
                cost[i]=.25*sq(x[i]-f[i]);
                z[i]=method==5?sq(x[i]):cost[i];
                if(method==2)slow[i]+=.25*(cost[i]-slow[i]);
                if(method==3)slow[i]=cost[i];
                if(method==8){
                    double d=.12*(cost[i]-slow[i]-slope[i]*avg[0]);
                    slow[i]+=d;slope[i]+=d*avg[0];
                    sum+=(i%2?-2:2)*cost[i];
                }
            }else{
                cost[i]=0;
                x[i]=method==7?0:f[i];
                z[i]=method==7?0:method==6?std::clamp(R.p[i],0.,1.):bid[i];
            }
        }
        avg[0]=sum/(n/2);
        P.observe(t,x);
        if(second)R.observe(t,z);
    }
    return std::max(P.worst,R.worst);
}
}
