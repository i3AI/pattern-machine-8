// Repeated Fold in a hierarchy of causal two-site, two-tick groups.
#include "fold.cpp"
namespace Tower {
using History::M;using History::V;using History::sq;
using Reflection::Point;using Reflection::reverse_map;
enum Mode108 {Use,Both,Own,Remove,Frozen,One,Delay,Flat};
struct Unit {M q[2];array<double,4> a,b;};
struct Record {Point f;V dy;double without,diagonal;};
struct Layer {
    int n,len;
    vector<Unit> w,g;
    vector<Record> mem;
    Layer(int n,int len):n(n),len(len),w(n),g(n),mem(n*(len+2)){}
    Record& event(int t,int i){return mem[(t+2)*n+i];}
    void reset(const double*& v){
        for(int i=0;i<n;i++){
            for(auto& q:w[i].q)for(auto& row:q)for(double& x:row)x=*v++;
            for(auto& x:w[i].a)x=*v++;
            for(auto& x:w[i].b)x=*v++;
            for(int t=-2;t<0;t++)for(auto& x:event(t,i).f.y)x=*v++;
        }
    }
    void snapshot(double*& v){
        for(int i=0;i<n;i++){
            for(auto& q:w[i].q)for(auto& row:q)for(double x:row)*v++=x;
            for(auto x:w[i].a)*v++=x;
            for(auto x:w[i].b)*v++=x;
            for(int t=-2;t<0;t++)for(auto x:event(t,i).f.y)*v++=x;
        }
    }
    void advance(int level,bool fixed){
        for(int i=0;i<n;i++){
            for(int t=-2;t<0;t++)event(t,i).f.y=event(len+t,i).f.y;
            if(fixed)continue;
            auto& u=w[i];auto& z=g[i];
            for(int a=0;a<2;a++){
                // Rescale sums before the existing B=64 Cayley step.
                if(level)for(auto& row:z.q[a])for(double& x:row)x*=double(B)/len;
                rotate_map<9>(u.q[a],z.q[a],Orth);
            }
            for(int j=0;j<4;j++){
                u.a[j]+=.2*limit(z.a[j]/len);
                u.b[j]+=.2*limit(z.b[j]/len);
            }
        }
    }
};
struct Net {
    int n,mode,top;
    vector<Layer> layers;
    Net(int n,int mode,const double* start):n(n),mode(mode),top(mode>=Delay?0:mode==One?1:2){
        layers.reserve(top+1);
        for(int l=0;l<=top;l++){
            layers.emplace_back(n>>l,B>>l);
            layers.back().reset(start);
        }
    }
    void forward(const double* x,double* p,int cut){
        for(int clock=1;clock<=B;clock++){
            for(int l=0;l<=top && !(clock% (1<<l));l++){
                Layer& s=layers[l];int t=(clock>>l)-1;
                for(int i=0;i<s.n;i++){
                    auto& r=s.event(t,i);auto& f=r.f;auto& w=s.w[i];
                    // Horizontal transmission travels one local tick.
                    f.u=s.event(t-1,(i+s.n-1)%s.n).f.y;
                    if(l==0){
                        f.u[0]=x[t*n+i];
                        for(int j=1;j<4;j++)f.u[j]=s.event(t-1,i).f.y[j];
                    }else{
                        for(int j=0;j<4;j++)f.u[j]=layers[l-1].event(2*t+j/2,2*i+j%2).f.y[4];
                    }
                    if(l==top)f.u[4]=s.event(t-(mode==Delay?2:1),i).f.y[4];
                    else f.u[4]=cut==l?0.:layers[l+1].event(t/2-1,i/2).f.y[2*(t%2)+i%2];
                    emit<9>(w.q[0],f.u,f.z,Orth);
                    f.before=f.z[0];f.z[0]=abs(f.before);
                    emit<9>(w.q[1],f.z,f.y,Orth);
                    if(!l)p[t*n+i]=w.a[0]*f.y[0]+w.b[0];
                    if(l<top && cut<0){
                        const auto& row=w.q[1][4];
                        double slope=row[0]*w.q[0][0][4]*(f.before<0?-1:1);
                        double absent=row[0]*abs(f.before-w.q[0][0][4]*f.u[4]);
                        for(int j=1;j<9;j++){
                            slope+=row[j]*w.q[0][j][4];
                            absent+=row[j]*(f.z[j]-w.q[0][j][4]*f.u[4]);
                        }
                        r.diagonal=slope;r.without=absent;
                    }
                    r.dy={};
                }
            }
        }
    }
    void backward(const double* x,const double* p,double* stats){
        for(auto& s:layers)for(auto& g:s.g)g={};
        for(int clock=B;clock>0;clock--){
            for(int l=top;l>=0;l--)if(!(clock%(1<<l))){
                Layer& s=layers[l];int t=(clock>>l)-1;
                for(int i=0;i<s.n;i++){
                    auto& r=s.event(t,i);auto& f=r.f;auto& u=s.w[i];auto& g=s.g[i];
                    V dy=r.dy;
                    if(l==0){
                        double e=x[(t+1)*n+i]-p[t*n+i];
                        g.a[0]+=e*f.y[0];g.b[0]+=e;dy[0]=u.a[0]*e;
                    }else if(t+1<s.len){
                        auto* a=stats+(l-1)*9;
                        for(int j=0;j<4;j++){
                            auto& child=layers[l-1].event(2*(t+1)+j/2,2*i+j%2);
                            double target=child.f.y[4],alt=child.without,d=child.diagonal;
                            double pred=u.a[j]*f.y[j]+u.b[j];
                            a[0]++;a[1]+=sq(target);a[2]+=sq(alt);a[3]+=sq(target-alt);
                            a[4]+=sq(d);a[5]+=u.a[j]*d;
                            a[6]+=sq(target-pred);a[7]+=sq(alt-pred);a[8]+=sq(f.y[j]);
                            if(mode==Both||mode==Own||mode==Remove){
                                double e=(mode==Remove?alt:target)-pred;
                                g.a[j]+=e*f.y[j];g.b[j]+=e;dy[j]+=u.a[j]*e;
                            }
                        }
                    }
                    V dz=reverse_map(u.q[1],g.q[1],f.z,dy);
                    if(f.before<0)dz[0]*=-1;
                    V dx=reverse_map(u.q[0],g.q[0],f.u,dz);
                    if(t>0){
                        auto& left=s.event(t-1,(i+s.n-1)%s.n).dy;
                        for(int j=5;j<9;j++)left[j]=dx[j];
                        if(!l)for(int j=1;j<4;j++)s.event(t-1,i).dy[j]=dx[j];
                    }
                    if(l==top){
                        int lag=mode==Delay?2:1;
                        if(t>=lag)s.event(t-lag,i).dy[4]=dx[4];
                    }else if(t>=2 && mode!=Own){
                        layers[l+1].event(t/2-1,i/2).dy[2*(t%2)+i%2]=dx[4];
                    }
                    if(l)for(int j=0;j<4;j++)layers[l-1].event(2*t+j/2,2*i+j%2).dy[4]=dx[j];
                }
            }
        }
        for(int l=0;l<=top;l++)layers[l].advance(l,l && mode==Frozen);
    }
};
extern "C" void tower108(int n,int blocks,int mode,const double* start,const double* x,
    double* p,const int* cuts,double* altered,double* stats,const int* marks,double* snap){
    Net net(n,mode,start);
    auto save=[&](int b){
        if(!marks||marks[b]<0)return;
        int nodes=n+(net.top>=1?n/2:0)+(net.top>=2?n/4:0);
        auto* z=snap+marks[b]*nodes*188;
        for(auto& u:net.layers)u.snapshot(z);
    };
    for(int b=0;b<blocks;b++){
        save(b);
        int u=b*n*B;
        if(cuts && cuts[b]>=0)for(int l=0;l<net.top;l++)
            net.forward(x+u,altered+(2*cuts[b]+l)*B*n,l);
        net.forward(x+u,p+u,-1);
        net.backward(x+u,p+u,stats+b*18);
    }
    save(blocks);
}
}
