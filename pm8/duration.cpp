// Retained lines as chains of two-coordinate maps. See experiments/106/DESIGN.md.
#include "lesson.cpp"
namespace Duration {
using namespace Lesson;
enum Variant {Learn,Frozen,Delay,Bank,Base,Joint,Full,Add};
using Cells=array<double,12>;
using Counts=array<int,5>;
using Pair=array<double,2>;
using Maps=array<Pair,12>;
using Grad=array<array<double,4>,12>;
using Frame106=array<Pair,12>;
Counts offsets(int mode){
    if(mode==Bank)return {0,0,1,4,12};
    if(mode==Base || mode>=Full)return {};
    return {0,3,6,9,12};
}
inline void line(const Counts& off,const Maps& q,Cells& state,V& h,Frame106* rec){
    for(int j=0;j<4;j++){
        double u=h[j+1];
        for(int k=off[j];k<off[j+1];k++){
            double v=state[k];if(rec)(*rec)[k]={u,v};
            auto [c,s]=q[k];
            state[k]=s*u-c*v;u=c*u+s*v;
        }
        h[j+1]=u;
    }
}
inline void backline(const Counts& off,const Maps& q,Cells& dv,V& dh,const Frame106* rec,Grad* grad){
    for(int j=0;j<4;j++){
        double r=dh[j+1];
        for(int k=off[j+1]-1;k>=off[j];k--){
            double a=dv[k];
            if(grad){
                auto [u,v]=(*rec)[k];auto& g=(*grad)[k];
                g[0]+=r*u;g[1]+=r*v;g[2]+=a*u;g[3]+=a*v;
            }
            auto [c,s]=q[k];dv[k]=s*r-c*a;r=c*r+s*a;
        }
        dh[j+1]=r;
    }
}
inline void move_cells(Maps& q,const Grad& grad){
    for(int k=0;k<12;k++){
        auto [a,b,d,e]=grad[k];auto [c,s]=q[k];
        double g=c*(b+d)+s*(e-a);
        double delta=2*atan(.1*g/max(double(B),2*sqrt(a*a+b*b+d*d+e*e)));
        double t=atan2(s,c)+delta;
        q[k]={cos(t),sin(t)};
    }
}
struct Entry {Point f;Frame106 line;Four value;bool got;};
inline void forward(const Op& u,V v,bool linear,Point& f){
    f.u=v;
    emit<D>(u.q[0],f.u,f.z,Orth);
    f.before=f.z[0];if(!linear)f.z[0]=abs(f.before);
    emit<D>(u.q[1],f.z,f.y,Orth);
}
inline void backward(const Op& u,const Entry& item,double e,bool linear,Op& grad,V& dy){
    const auto& f=item.f;
    grad.a+=e*f.y[0];grad.b+=e;dy[0]=u.a*e;
    V dz=reverse_map(u.q[1],grad.q[1],f.z,dy);
    if(!linear && f.before<0)dz[0]*=-1;
    dy=reverse_map(u.q[0],grad.q[0],f.u,dz);
}
inline void update(Op& u,Op& g){
    for(int a=0;a<2;a++)rotate_map<D>(u.q[a],g.q[a],Orth);
    u.a+=.2*limit(g.a/B);u.b+=.2*limit(g.b/B);
}
extern "C" void train106(int n,int steps,int mode,const unsigned char* fire,const double* x,
    const double* start,const double* initial,double* p,const int* slots,double* snapshots){
    System sys(n);sys.restore(start);
    auto& w=sys.w;auto& h=sys.h;
    vector<Model> model(n);vector<Mail> mail(n);
    vector<Entry> buffer(66*n);
    vector<int> left(n);
    auto event=[&](int i,int t)->Entry&{return buffer[66*i+t%66];};
    vector<Maps> q(n);vector<Cells> mem(n),dm(n);vector<Grad> grad(n);
    Counts off=offsets(mode);bool tune=(mode==Learn||mode==Joint);
    bool linear=mode==Add;
    for(int i=0;i<n;i++)for(int k=0;k<12;k++)
        q[i][k]=Pair{initial[i*24+2*k],initial[i*24+2*k+1]};
    double stats[10]{};
    auto save=[&](int t){
        if(slots[t]<0)return;
        auto* v=snapshots+slots[t]*n*209;
        sys.save(v);v+=n*173;
        for(int i=0;i<n;i++){
            for(auto& pair:q[i])for(auto z:pair)*v++=z;
            for(double z:mem[i])*v++=z;
        }
    };
    save(0);
    for(int t=0;t<steps;t++){
        for(int i=0;i<n;i++){
            auto& rec=event(i,t);rec.got=false;rec.value={};
            V v=h[(i+n-1)%n];v[0]=x[t*n+i];
            for(int j=1;j<=4;j++)v[j]=h[i][j];
            forward(w[i],v,linear,rec.f);
            p[t*n+i]=w[i].a*rec.f.y[0]+w[i].b;
        }
        for(int i=0;i<n;i++){
            auto& r=event(i,t);h[i]=r.f.y;
            line(off,q[i],mem[i],h[i],tune?&r.line:nullptr);
        }
        // State after t and maps BEFORE any use of x[t+1], including for learning.
        save(t+1);
        if(mode>=Joint){
            if((t+1)%B)continue;
            for(int i=0;i<n;i++){sys.grad[i]={};sys.back[i]={};dm[i]={};grad[i]={};}
            for(int a=t;a>t-B;a--){
                for(int i=0;i<n;i++){
                    auto& rec=event(i,a);auto& dy=sys.back[i];
                    backline(off,q[i],dm[i],dy,&rec.line,tune?&grad[i]:nullptr);
                    backward(w[i],rec,x[(a+1)*n+i]-p[a*n+i],linear,sys.grad[i],dy);
                    for(int j=1;j<D;j++)sys.delta[j<=4?i:(i+n-1)%n][j]=dy[j];
                }
                sys.back.swap(sys.delta);
            }
            for(int i=0;i<n;i++){
                update(w[i],sys.grad[i]);
                if(tune)move_cells(q[i],grad[i]);
            }
            continue;
        }
        for(int i=0;i<n;i++)if(t && fire[(t-1)*n+(i+1)%n]){
            auto& m=mail[i];int rows=m.b-m.a;
            Basis feats[B];
            for(int k=0;k<rows;k++){
                int a=m.a+k;auto& r=event(i,a);
                feats[k]=feature(Input,r.f,nullptr);
                if(a>=left[i]){r.value=m.g[k];r.got=true;}
            }
            model[i].fit(9,rows,feats,m.g,0);
        }
        for(int i=0;i<n;i++){
            if(!fire[t*n+i])continue;
            auto& u=w[i];Op g{};V dy{};Cells dv{};Grad dg{};
            auto& packet=mail[(i+n-1)%n];
            packet.a=max(0,left[i]-1);packet.b=t;
            for(int a=t;a>=left[i];a--){
                auto& r=event(i,a);
                if(!r.got)r.value=model[i].predict(9,feature(Input,r.f,nullptr),stats);
                for(int j=5;j<9;j++)dy[j]=r.value[j-5];
                backline(off,q[i],dv,dy,&r.line,tune?&dg:nullptr);
                backward(u,r,x[(a+1)*n+i]-p[a*n+i],false,g,dy);
                if(a)for(int j=0;j<4;j++)packet.g[a-1-packet.a][j]=dy[5+j];
            }
            left[i]=t+1;update(u,g);
            if(tune)move_cells(q[i],dg);
        }
    }
}

// Each query uses only the last twelve sites (including one boundary state) ending at E. The artificial
// boundary is outside the causal cone at every step that affects E.
inline V trans(const M& q,const V& v){
    V r{};for(int a=0;a<D;a++)for(int b=0;b<D;b++)r[b]+=q[a][b]*v[a];
    return r;
}
extern "C" void ask106(int n,int mode,int count,const double* x,const double* initial,
    const int* spec,const double* snapshots,double* out){
    Counts off=offsets(mode);
    System sys(12);
    for(int k=0;k<count;k++,spec+=5,out+=18){
        int b=spec[0],r=spec[1],d=spec[2],w=spec[3],slot=spec[4];
        int h=max(d,w)+2,base=16*r+5;
        auto* s=snapshots+slot*n*209;
        for(int test=0;test<=16;test++){
            bool act=test==16,restore=test>=8&&!act;
            if(act && d!=w)continue;
            if(restore && mode!=Learn && mode!=Joint)continue;
            Maps q[12];Cells mem[12];
            for(int i=0;i<=11;i++){
                int j=(base+i)%n;const double* v=s+j*173;
                auto& u=sys.w[i];
                for(auto& mat:u.q)for(auto& row:mat)for(auto& z:row)z=*v++;
                u.a=*v++;u.b=*v++;for(auto& z:sys.h[i])z=*v++;
                auto* m=s+173*n+36*j;
                auto* a=restore?initial+24*j:m;
                for(auto& pair:q[i])for(auto& z:pair)z=*a++;
                copy_n(m+24,12,mem[i].begin());
            }
            int sign[12][12];
            for(int t=0;t<=h;t++){
                for(int i=11;i>=11-h+t;i--){
                    V v=sys.h[i];
                    for(int j=5;j<9;j++)v[j]=i?sys.h[i-1][j]:0;
                    v[0]=act && t?0:x[(b-h+t)*n+(base+i)%n];
                    if(t==h-d-2 && i==11-d)v[0]=act?0:(test&4?1:-1);
                    if(t==h-d-2 && i==12-d)v[0]=act?0:(test&2?1:-1);
                    if(!act && t==h-w-2 && i==9)v[0]=test&1?1:-1;
                    Point f;
                    forward(sys.w[i],v,mode==Add,f);
                    sign[t][i]=(mode==Add||f.before>=0)?1:-1;
                    sys.h[i]=f.y;
                    line(off,q[i],mem[i],sys.h[i],nullptr);
                }
            }
            if(!act){out[test]=sys.w[11].a*sys.h[11][0]+sys.w[11].b;continue;}
            Cells dm[12]{};
            for(auto& v:sys.back)v={};
            sys.back[11][0]=sys.w[11].a;
            for(int t=h;t>=0;t--){
                for(auto& v:sys.delta)v={};
                for(int i=11-h+t;i<=11;i++){
                    auto& dy=sys.back[i];
                    backline(off,q[i],dm[i],dy,nullptr,nullptr);
                    V z=trans(sys.w[i].q[1],dy);z[0]*=sign[t][i];
                    V dx=trans(sys.w[i].q[0],z);
                    if(!t && (i==11-d||i==12-d))out[16+i-11+d]=dx[0];
                    for(int j=1;j<=4;j++)sys.delta[i][j]=dx[j];
                    if(i)for(int j=5;j<9;j++)sys.delta[i-1][j]=dx[j];
                }
                sys.back.swap(sys.delta);
            }
        }
    }
}
}
