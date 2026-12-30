// Reuse 031's digital interface, matrix operations and normalized delta rule.
#include "reciprocal.cpp"
namespace routes {
using namespace pm;
enum {Check,Echo,LinkScore,Force,Average,Direct,Gated,OldEnd,Locked,Known,Off,Count};
struct History {
    double errors[64]{},power[64]{},sum=0,base=0;
    int count=0;
    void add(double err,double truth){
        int i=count++%64;
        sum+=err-errors[i];base+=truth-power[i];
        errors[i]=err;power[i]=truth;
    }
    void add(const V& pred,const V& y){add(norm(minus(pred,y)),norm(y));}
    double value()const{return count>=16&&base>1e-8?1-sum/base:-1e6;}
};
V digit(V x){for(double& v:x)v=q(v,7,.3);return x;}
V back(const Link& l,const V& x){
    V y=emit<3>(l,x);
    for(double& v:y)v=std::clamp(v,-2.1,2.1);
    return y;
}
struct Edge {
    Link w{};
    History quality;
    void learn(const V& x,const V& b,double* logs){
        V e=minus(b,read<3>(w,x)),f=minus(x,back(w,b));
        logs[0]=norm(e)+norm(f);logs[1]=norm(b)+norm(x);
        quality.add(logs[0],logs[1]);
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            double u=.08*(e[i]*x[j]/(1+norm(x))+f[j]*b[i]/(1+norm(b)));
            w[3*i+j]=std::clamp(w[3*i+j]+u,-2.,2.);
        }
    }
};
struct Choice {
    double gain=-1e6;
    int best=-1;
    void offer(int k,double s){if(s>gain){gain=s;best=k;}}
    int use()const{return gain>.05?best:-1;}
};
struct Pending {
    int side=-1,k=-1;
    V source{},estimate{},echo{},direct{};
};
struct Net {
    Edge links[2][4];
    Link original[2][4]{},direct[2]{};
    History value[2][4],cycle[2][4],gate[2];
    int locked[2]{-1,-1};
    Pending pending;
    bool seen(int k)const{return links[0][k].quality.count&&links[1][k].quality.count;}
    void capture(){
        for(int i=0;i<2;i++){
            Choice c;
            for(int k=0;k<4;k++){
                original[i][k]=links[i][k].w;
                if(seen(k))c.offer(k,value[i][k].value());
            }
            locked[i]=c.use();
        }
    }
    V path(int i,int k,const V& x,bool old=false)const{
        if(k<0||!seen(k))return V{};
        return back(old?original[1-i][k]:links[1-i][k].w,digit(read<3>(links[i][k].w,x)));
    }
    // Stateless issue. Observed bridge data and the privileged address are absent.
    Pending issue(int i,int probe,const V& x,bool frozen,V* pred,int* choice,double* scores)const{
        Choice c,h,l;
        int num=0;
        V avg{};
        for(int k=0;k<4;k++){
            double a=value[i][k].value(),b=cycle[i][k].value();
            double v=std::min(links[0][k].quality.value(),links[1][k].quality.value());
            scores[k]=a;scores[4+k]=b;scores[8+k]=v;
            if(!seen(k))continue;
            c.offer(k,a);h.offer(k,b);l.offer(k,v);
            auto y=path(i,k,x);
            for(int j=0;j<3;j++)avg[j]+=y[j];
            num++;
        }
        scores[12]=gate[i].value();
        choice[0]=c.use();choice[1]=h.use();choice[2]=l.use();choice[3]=c.best;
        choice[4]=frozen?locked[i]:choice[0];
        for(int m=0;m<=Force;m++)pred[m]=path(i,choice[m],x);
        if(num)for(int j=0;j<3;j++)pred[Average][j]=avg[j]/num;
        pred[Direct]=read<3>(direct[i],x);
        if(scores[12]>.05)pred[Gated]=pred[Direct];
        pred[OldEnd]=path(i,choice[0],x,frozen);
        pred[Locked]=path(i,choice[4],x);
        Pending p;
        p.side=i;p.source=x;p.direct=pred[Direct];
        if(seen(probe)){
            p.k=probe;
            p.estimate=path(i,probe,x);
            p.echo=path(1-i,probe,digit(p.estimate));
        }
        return p;
    }
    void observe(int i,int k,const V& x,const V& b,const Pending& next,double* logs){
        int j=pending.side;
        if(j>=0&&i!=j){
            if(pending.k>=0){
                value[j][pending.k].add(pending.estimate,x);
                cycle[j][pending.k].add(pending.echo,pending.source);
            }
            gate[j].add(pending.direct,x);
            change<3>(direct[j],minus(x,pending.direct),pending.source);
        }
        links[i][k].learn(x,b,logs);
        pending=next;
    }
    void save(double* s)const{
        for(int i=0;i<2;i++)for(int k=0;k<4;k++)for(double v:links[i][k].w)*s++=v;
        for(auto& m:direct)for(double v:m)*s++=v;
    }
};
}
extern "C" void routes_run(int n,int change,const int* schedule,const double* samples,
 const int* privilege,float* pred,int* choice,float* scores,float* probes,double* loss,double* state){
    using namespace routes;
    Net net;
    for(int t=0;t<n;t++){
        if(t==change)net.capture();
        if(t%1024==0)net.save(state+90*(t/1024));
        int i=schedule[3*t],k=schedule[3*t+1],probe=schedule[3*t+2];
        V x{},b{},y[Count]{};
        std::copy_n(samples+6*t,3,x.data());
        std::copy_n(samples+6*t+3,3,b.data());
        double z[13];
        Pending p=net.issue(i,probe,x,t>=change,y,choice+t*5,z);
        // The reference query cannot update either the chosen route or the network.
        y[Known]=net.path(i,privilege[t],x);
        for(int j=0;j<13;j++)scores[13*t+j]=z[j];
        for(int j=0;j<3;j++){
            probes[6*t+j]=p.estimate[j];probes[6*t+3+j]=p.echo[j];
            for(int m=0;m<Count;m++)pred[(t*Count+m)*3+j]=y[m][j];
        }
        net.observe(i,k,x,b,p,loss+2*t);
    }
    net.save(state+n/1024*90);
}
