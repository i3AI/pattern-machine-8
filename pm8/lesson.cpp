// A packet is addressed to its sender's previous origin, arriving a tick later.
#include "timing.cpp"
namespace Lesson {
using namespace Potential;
using Four=array<double,4>;
using Basis=array<double,18>;
enum Kind {Span,RandomPlane,Input,Public,Shift,Late};
struct Event {Point f;Four value;bool received;};
struct Mail {int a,b; Four g[B];};
Basis feature(int kind,const Point& f,const double* plane){
    Basis h;
    if(kind==Public){
        int k=0;
        for(int a=5;a<9;a++)h[k++]=f.y[a];
        for(int a=5;a<9;a++)for(int b=a;b<9;b++)h[k++]=f.y[a]*f.y[b];
        for(int a=5;a<9;a++)h[k++]=f.y[a]*f.y[a]*f.y[a];
    }else{
        double v=f.before;
        if(kind==RandomPlane){
            v=0;for(int a=0;a<D;a++)v+=f.u[a]*plane[a];
        }
        for(int a=0;a<D;a++){h[a]=f.u[a];h[9+a]=v<0?-f.u[a]:f.u[a];}
    }
    return h;
}
struct Model{
    Four beta[18]{};
    void fit(int d,int rows,const Basis* f,const Four* g,int shift){
        if(!rows)return;
        double mat[18][22]{};
        for(int j=0;j<d;j++)mat[j][j]=1;
        for(int k=0;k<rows;k++){
            const auto& y=g[(k+shift)%rows];
            for(int a=0;a<d;a++){
                double v=f[k][a];
                for(int b=a;b<d;b++)mat[a][b]+=v*f[k][b];
                for(int b=0;b<4;b++)mat[a][d+b]+=v*y[b];
            }
        }
        // Eliminate the upper triangle of a positive definite normal matrix.
        for(int a=0;a<d;a++){
            double inv=1/mat[a][a];
            for(int j=a+1;j<d;j++){
                double q=mat[a][j]*inv;
                for(int k=j;k<d+4;k++)mat[j][k]-=q*mat[a][k];
            }
            for(int b=a+1;b<d+4;b++)mat[a][b]*=inv;
        }
        for(int a=d-1;a>=0;a--){
            for(int b=0;b<4;b++)beta[a][b]=mat[a][d+b];
            for(int j=a+1;j<d;j++)for(int b=0;b<4;b++)beta[a][b]-=mat[a][j]*beta[j][b];
        }
    }
    Four predict(int d,const Basis& f,double* stats){
        Four y{};
        for(int j=0;j<d;j++)for(int a=0;a<4;a++)y[a]+=f[j]*beta[j][a];
        double sum=0;for(double v:y)sum+=v*v;
        if(sum>1){stats[4]++;double scale=1/sqrt(sum);for(double& v:y)v*=scale;}
        return y;
    }
};
extern "C" void local104(int n,int steps,int mode,const unsigned char* fire,const double* x,
    const double* start,const double* plane,double* p,double* stats,double* log,double* trace){
    System sys(n);sys.restore(start);
    auto& w=sys.w;auto& h=sys.h;
    vector<Model> model(n);vector<Mail> mail(n);
    vector<Event> buffer(66*n);
    vector<M> version(mode==Late?n*66:0);
    vector<Op> held(n);vector<int> left(n);
    auto event=[&](int i,int t)->Event&{return buffer[66*i+t%66];};
    int d=mode==Input?9:18;
    for(int t=0;t<steps;t++){
        double* z=stats+10*(t/B);
        for(int i=0;i<n;i++){
            auto& rec=event(i,t);rec.received=false;rec.value={};
            auto& f=rec.f;auto& u=w[i];
            f.u=h[(i+n-1)%n];f.u[0]=x[t*n+i];
            for(int j=1;j<=4;j++)f.u[j]=h[i][j];
            emit<D>(u.q[0],f.u,f.z,Orth);f.before=f.z[0];f.z[0]=abs(f.before);
            emit<D>(u.q[1],f.z,f.y,Orth);
            p[t*n+i]=u.a*f.y[0]+u.b;
            if(mode==Late)version[66*i+t%66]=u.q[1];
        }
        // Deliver every old packet before allowing any new releases.
        for(int i=0;i<n;i++)if(t && fire[(t-1)*n+(i+1)%n]){
            auto& m=mail[i];int rows=m.b-m.a;
            Basis feats[B];
            z[5]++;z[6]+=rows;
            for(int k=0;k<rows;k++){
                int s=m.a+k;auto& r=event(i,s);
                if(mode!=Late)feats[k]=feature(mode,r.f,plane+9*i);
                if(s<left[i]){
                    z[0]++;
                    for(int a=0;a<4;a++){
                        z[1]+=sq(m.g[k][a]-r.value[a]);z[2]+=sq(m.g[k][a]);
                    }
                    if(mode==Late){
                        auto& g=held[i];V dy{};
                        for(int a=0;a<4;a++)dy[a+5]=m.g[k][a];
                        V dz=reverse_map(version[66*i+s%66],g.q[1],r.f.z,dy);
                        if(r.f.before<0)dz[0]*=-1;
                        for(int a=0;a<D;a++)for(int b=0;b<D;b++)g.q[0][a][b]+=dz[a]*r.f.u[b];
                    }
                }else{
                    r.value=m.g[k];r.received=true;
                }
                if(trace){
                    double* v=trace+(s*n+i)*10;
                    v[5]=t;copy(m.g[k].begin(),m.g[k].end(),v+6);
                }
            }
            if(mode!=Late)model[i].fit(d,rows,feats,m.g,mode==Shift?rows/2:0);
        }
        for(int i=0;i<n;i++){
            h[i]=event(i,t).f.y;
            if(!fire[t*n+i])continue;
            auto& u=w[i];Op g=held[i];held[i]={};V dy{};
            auto& packet=mail[(i+n-1)%n];
            packet.a=max(0,left[i]-1);packet.b=t;
            z[7]++;
            for(int s=t;s>=left[i];s--){
                auto& r=event(i,s);auto& f=r.f;
                double e=x[(s+1)*n+i]-p[s*n+i];
                g.a+=e*f.y[0];g.b+=e;dy[0]=u.a*e;
                if(!r.received){
                    z[3]++;
                    if(mode!=Late)r.value=model[i].predict(d,feature(mode,f,plane+9*i),z);
                }else z[8]++;
                if(trace){
                    double* v=trace+(s*n+i)*10;
                    v[0]=t;copy(r.value.begin(),r.value.end(),v+1);
                }
                for(int j=5;j<9;j++)dy[j]=r.value[j-5];
                V dz=reverse_map(u.q[1],g.q[1],f.z,dy);
                if(f.before<0)dz[0]*=-1;
                dy=reverse_map(u.q[0],g.q[0],f.u,dz);
                if(s)for(int j=0;j<4;j++)packet.g[s-1-packet.a][j]=dy[5+j];
            }
            left[i]=t+1;
            for(int a=0;a<2;a++)rotate_map<D>(u.q[a],g.q[a],Orth);
            u.a+=.2*limit(g.a/B);u.b+=.2*limit(g.b/B);
        }
        if(log)sys.save(log+t*n*173);
    }
}
extern "C" void global104(int n,int blocks,const double* x,const double* start,
    const int* slots,double* p,double* tape,double* weights){
    System sys(n);sys.restore(start);
    Ports ports(n/2);for(int i=0;i<n/2;i++)ports[i]=i+1;
    for(int b=0;b<blocks;b++){
        int a=slots[b];if(a>=0)sys.save(weights+a*n*173);
        sys.step(ports,x+b*B*n,p+b*B*n,nullptr,true,a>=0);
        if(a<0)continue;
        for(int i=0;i<n;i++)for(int t=0;t<B-1;t++){
            auto& f=sys.tape[t*n+i];
            auto& back=sys.ctx[(t+1)*n+(i+1)%n].g;
            auto* y=tape+((a*n+i)*(B-1)+t)*32;
            for(auto v:f.u)*y++=v;
            for(auto v:f.z)*y++=v;
            for(auto v:f.y)*y++=v;
            *y++=f.before<0?-1:1;
            for(int j=5;j<9;j++)*y++=back[j];
        }
    }
}
}
