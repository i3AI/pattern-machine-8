// Reuse the 027 codebook, continuous bank and message update. No replay archive.
#include "parts.cpp"
namespace fusion {
enum Model {Blend,Residual,LocalOnly,Distant,Convex,Drop,OldReader,Global,Best,Repeat};
enum Field {Slot,Hit,Alarm,Vote,Beta,A,B,Weight,Ga,Gb,L0,L1,F0,F1,Cost,Rows,Fields};
struct Fit {
    double l=0,c=0,r=0,u=0,v=0;
    void gains(double& a,double& b)const{
        double den=(l+1)*(r+1)-c*c;
        a=clip(((r+1)*u-c*v)/den,2);
        b=clip(((l+1)*v-c*u)/den,2);
    }
    double convex()const{return std::clamp((v-u-c+l)/(l+r-2*c+1),0.,1.);}
    void write(int d,const double* p,const double* t,const double* y){
        l*=.98;c*=.98;r*=.98;u*=.98;v*=.98;
        for(int k=0;k<d;k++){
            l+=p[k]*p[k];c+=p[k]*t[k];r+=t[k]*t[k];u+=p[k]*y[k];v+=t[k]*y[k];
        }
    }
};
struct Branch {
    Link shared,reference,recent,early;
    void init(const double* two,int d){
        for(int j=0;j<C;j++)shared.reset(j,d,2,two,true);
        reference=recent=early=shared;
    }
    void reset(int j,const double* two,int d){
        for(Link* l:{&shared,&reference,&recent})l->reset(j,d,2,two,false);
    }
};
struct Unit {
    int d,i=0,alarm=0,key[8]{};
    const double* two;
    const uint8_t* table;
    Bank bank;
    Branch branch[2];
    Fit local[C],old[C],global;
    double prev[2]{},cov[C]{},power[C]{},odds[256]{},limit=0;
    uint8_t sequence[5120]{},past[10][6]{};
    int ref[256]{};
    Unit(int d,const double* two,const uint8_t* table):d(d),two(two),table(table){
        for(auto& b:branch)b.init(two,d);
    }
    void boundary(){
        if(i>=5120){
            int older[256]{},recent[256]{},now[256]{};
            for(int q=i-5120;q<i;q++){
                auto c=sequence[q%5120];
                if(q<i-1024)older[c]++;else now[c]++;
                if(q>=i-4096)recent[c]++;
            }
            if(!alarm){
                double tv=0;
                for(int h=0;h<256;h++)tv+=std::abs(4*now[h]-older[h])/8192.;
                if(i<=8192)limit=std::max(limit,1.75*tv);
                else if(tv>limit){alarm=i;std::copy_n(older,256,ref);}
            }
            if(alarm)for(int h=0;h<256;h++)odds[h]=std::log((ref[h]+1.)/(recent[h]+1.));
        }
        if(!alarm)for(auto& b:branch)b.reference=b.shared;
    }
    void step(const double* x,const double* f,const double* next,double* out,double* log){
        if(i==12000){branch[0].early=branch[0].shared;std::copy_n(local,C,old);}
        if(i&&i%1024==0)boundary();
        for(int k=d*4-1;k>=d;k--)key[k]=key[k-d];
        for(int k=0;k<d;k++){
            key[k]=i?code(x[k]-prev[k]):0;
            prev[k]=x[k];
        }
        double mean[2]{},zero[2]{};
        log[Cost]=bank.n;
        bool matched;
        int j=bank.query(key,4*d,C,d,false,mean,matched);
        if(!matched){
            for(auto& b:branch)b.reset(j,two,d);
            cov[j]=power[j]=0;local[j]=Fit{};
        }
        Trace t;
        double ll=0;
        for(int age=5;age<=10&&age<=i;age++){
            auto* row=past[(i-age)%10];
            ll+=odds[row[0]];
            for(int q=0;q<6;q++)t.add(row[q]&127,row[q]>=128?-1:1);
        }
        t.normalize();
        for(int h=0;h<6;h++){
            uint8_t val=0;
            for(int k=0;k<4*d;k++)val^=table[(h*4*d+k)*64+key[k]+32];
            past[i%10][h]=val;
        }
        sequence[i%5120]=past[i%10][0];
        double beta=cov[j]/(1+power[j]);
        local[j].gains(log[A],log[B]);global.gains(log[Ga],log[Gb]);
        log[Slot]=j;log[Hit]=matched;log[Alarm]=alarm;log[Vote]=alarm?(ll>0?0:1):-1;
        log[Beta]=beta;log[Weight]=local[j].convex();log[Rows]=t.n;
        double* p=out+LocalOnly*d;
        double* top=out+Distant*d;
        for(int k=0;k<d;k++){
            log[L0+k]=mean[k];log[F0+k]=f[k];
            p[k]=mean[k]+beta*f[k];
        }
        double sp[2][2]{},sz[2][2]{},rp[2][2]{},rz[2][2]{};
        if(matched){
            for(int m=0;m<2;m++){
                auto& b=branch[m];auto* base=m?p:zero;
                b.shared.query(t,j,d,2,base,sp[m],sz[m]);
                if(alarm){
                    b.recent.query(t,j,d,2,base,rp[m],rz[m]);
                    if(ll>0){
                        double z[2];
                        b.reference.query(t,j,d,2,base,out+(m?Residual:Distant)*d,z);
                    }else std::copy_n(rp[m],d,out+(m?Residual:Distant)*d);
                }else std::copy_n(sp[m],d,out+(m?Residual:Distant)*d);
            }
#ifdef RECOMBINE
            // Only the secondary replay changes the second calibration feature.
            for(int k=0;k<d;k++)top[k]=out[Residual*d+k]-p[k];
#endif
            double original[2]{},oa=0,ob=0;
            if(i>=12000){
                branch[0].early.read(j,d,2,zero,original,sz[0]);old[j].gains(oa,ob);
            }
            for(int k=0;k<d;k++){
                out[Blend*d+k]=log[A]*p[k]+log[B]*top[k];
                out[Convex*d+k]=p[k]+log[Weight]*(top[k]-p[k]);
                out[Drop*d+k]=out[Residual*d+k]-mean[k];
                out[OldReader*d+k]=oa*p[k]+ob*original[k];
                out[Global*d+k]=log[Ga]*p[k]+log[Gb]*top[k];
            }
        }
        // Best alone gets the next outcome. No candidate can read its result.
        if(next){
            double y[2],ep=0,et=0;
            for(int k=0;k<d;k++){
                y[k]=code(next[k]-x[k])*.25;
                ep+=(p[k]-y[k])*(p[k]-y[k]);
                et+=(top[k]-y[k])*(top[k]-y[k]);
            }
            std::copy_n(ep<=et?p:top,d,out+Best*d);
            if(matched){
                for(int m=0;m<2;m++){
                    branch[m].shared.learn(t,j,d,2,y,sp[m],sz[m],false);
                    if(alarm)branch[m].recent.learn(t,j,d,2,y,rp[m],rz[m],false);
                }
                local[j].write(d,p,top,y);global.write(d,p,top,y);
                cov[j]*=.98;power[j]*=.98;
                for(int k=0;k<d;k++){cov[j]+=f[k]*y[k];power[j]+=f[k]*f[k];}
            }
            bank.write(j,y,d,i);
        }
        i++;
    }
};
}
extern "C" void fusion_run(int d,int forks,const int* bounds,const double* samples,const double* drive,
 const double* two,const uint8_t* table,double* pred,double* log){
    fusion::Unit initial(d,two,table);
    auto step=[&](fusion::Unit& state,int i,int next){
        state.step(samples+i*d,drive+i*d,next<0?nullptr:samples+next*d,pred+i*M*d,log+i*fusion::Fields);
    };
    for(int i=0;i<bounds[0]-1;i++)step(initial,i,i+1);
    for(int b=0;b<forks;b++){
        auto branch=initial;
        step(branch,bounds[0]-1,bounds[b]);
        for(int i=bounds[b];i<bounds[b+1];i++)step(branch,i,i+1<bounds[b+1]?i+1:-1);
    }
}
