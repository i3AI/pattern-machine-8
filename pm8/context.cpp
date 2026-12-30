// 028 uses the exact bank, trace normalization, read and learning operations of 027.
#include "parts.cpp"
#include <vector>
namespace context {
constexpr int B=1024, H=4*B;
enum Method {Select,Shared,Broad,Always,TrueRoute,Expert,Early,Invert,Bare,Repeat};
enum Column {Address,Hit,Alarm,Distance,Limit,LogOdds,Use,Recognized,AgeN,RecentN,
             OldAdv,NewAdv,Score,Enabled,Visits,LocalCount,Rows,Cols};
struct Record {
    uint8_t feature=0, codes[36]{};
    int j=-1, gen=0;
    double local[2]{},target[2]{};
    Trace unpack() const {
        Trace t;
        for(auto b:codes)t.add(b&127,b>=128?-1:1);
        t.normalize();
        return t;
    }
};
struct Risk {
    int n=0;
    double energy=0,delta=0;
    double gain() const{return delta/std::max(1.,energy);}
};
struct Router {
    int d,i=0,alarm=0,key[8]{},generation[C]{},enabled=0;
    double prev[2]{},distance=0,limit=0,odds[256]{};
    uint8_t past[10][6]{};
    Bank bank;
    Link live,wide,frozen,second,early,specialist[2];
    const double *two,*four;
    const uint8_t *table;
    std::vector<Record> ring,archive;
    Risk risk[2][C]{};
    bool split[C]{};
    int visits=0;
    Router(int dim,const double* two,const double* four,const uint8_t* table):
        d(dim),two(two),four(four),table(table),ring(5*B){
        for(int j=0;j<C;j++){
            live.reset(j,d,2,two,true);
            wide.reset(j,d,4,four,true);
        }
        specialist[0]=specialist[1]=second=early=frozen=live;
    }
    void recheck(){
        std::fill_n(odds,256,0.);
        int oldHist[256]{},nowHist[256]{};
        for(int j=0;j<C;j++)risk[0][j]=risk[1][j]=Risk{};
        for(int q=0;q<H;q++){
            const auto& r=ring[(i-H+q)%(5*B)];
            oldHist[archive[q].feature]++;nowHist[r.feature]++;
            if(i-alarm<H)continue;
            for(int k=0;k<2;k++){
                const auto& packet=k?r:archive[q];
                int j=packet.j;
                if(j<0||generation[j]!=packet.gen)continue;
                visits++;
                auto t=packet.unpack();
                double a[2],b[2],z[2];
                live.query(t,j,d,2,packet.local,a,z);
                (k?second:frozen).query(t,j,d,2,packet.local,b,z);
                auto& cost=risk[k][j];
                cost.n++;
                for(int l=0;l<d;l++){
                    double y=packet.target[l],sa=a[l]-y,sb=b[l]-y;
                    cost.energy+=y*y;
                    cost.delta+=sa*sa-sb*sb;
                }
            }
        }
        for(int h=0;h<256;h++)odds[h]=std::log((oldHist[h]+1.)/(nowHist[h]+1.));
        enabled=0;
        for(int j=0;j<C;j++){
            split[j]=risk[0][j].n>=8&&risk[1][j].n>=8&&
                      .5*(risk[0][j].gain()+risk[1][j].gain())>.1;
            enabled+=split[j];
        }
    }
    void boundary(){
        if(!alarm&&i>=5*B){
            int v[256]{};
            for(int q=i-5*B;q<i;q++)v[ring[q%(5*B)].feature]+=q<i-B?-1:4;
            distance=0;
            for(int n:v)distance+=std::abs(n)/(2.*H);
            if(i<=8*B)limit=std::max(limit,1.75*distance);
            else if(distance>limit){
                alarm=i;
                archive.reserve(H);
                for(int q=i-5*B;q<i-B;q++)archive.push_back(ring[q%(5*B)]);
            }
        }
        if(!alarm)frozen=live;
        else recheck();
    }
    void step(const double* x,const double* next,int label,double* pred,double* log){
        if(i==12000)early=live;
        if(i&&i%B==0)boundary();
        for(int k=4*d-1;k>=d;k--)key[k]=key[k-d];
        for(int k=0;k<d;k++){
            key[k]=i?code(x[k]-prev[k]):0;
            prev[k]=x[k];
        }
        double* local=pred+Bare*d;
        bool matched;
        log[LocalCount]=bank.n;
        int j=bank.query(key,4*d,C,d,false,local,matched);
        if(!matched){
            generation[j]++;
            for(Link* l:{&live,&second,&frozen,&specialist[0],&specialist[1]})l->reset(j,d,2,two,false);
            wide.reset(j,d,4,four,false);
            risk[0][j]=risk[1][j]=Risk{};
            if(split[j]){split[j]=false;enabled--;}
        }
        auto& r=ring[i%(5*B)];
        r.j=matched&&i>=10?j:-1;r.gen=generation[j];
        double ll=0;
        Trace t;
        for(int age=5;age<=10&&age<=i;age++){
            auto* row=past[(i-age)%10];
            ll+=odds[row[0]];
            for(int k=0;k<6;k++){
                uint8_t b=row[k];
                t.add(b&127,b>=128?-1:1);
                r.codes[(age-5)*6+k]=b;
            }
        }
        t.normalize();
        for(int h=0;h<6;h++){
            uint8_t b=0;
            for(int k=0;k<4*d;k++)b^=table[(h*4*d+k)*64+key[k]+32];
            past[i%10][h]=b;
        }
        r.feature=past[i%10][0];
        for(int m=0;m<Bare;m++)std::copy_n(local,d,pred+m*d);
        double z[2]{},zw[4]{},zo[2]{},zs[2]{},ze[2]{},old[2]{},fresh[2]{};
        bool useOld=ll>0;
        if(matched){
            live.query(t,j,d,2,local,pred+Shared*d,z);
            wide.query(t,j,d,4,local,pred+Broad*d,zw);
            specialist[label].query(t,j,d,2,local,pred+Expert*d,ze);
            if(i>=12000)early.read(j,d,2,local,pred+Early*d,z);
            if(alarm){
                frozen.query(t,j,d,2,local,old,zo);
                second.query(t,j,d,2,local,fresh,zs);
            }
            for(int k=0;k<d;k++){
                double base=pred[Shared*d+k];
                pred[Always*d+k]=alarm?(useOld?old[k]:fresh[k]):base;
                pred[TrueRoute*d+k]=alarm?(label?fresh[k]:old[k]):base;
                pred[Select*d+k]=split[j]?pred[Always*d+k]:base;
                pred[Invert*d+k]=split[j]?(useOld?fresh[k]:old[k]):base;
            }
        }
        log[Address]=j;log[Hit]=matched;log[Alarm]=alarm;log[Distance]=distance;log[Limit]=limit;
        log[LogOdds]=ll;log[Use]=split[j];log[Recognized]=alarm?int(!useOld):-1;
        log[AgeN]=risk[0][j].n;log[RecentN]=risk[1][j].n;
        log[OldAdv]=risk[0][j].gain();log[NewAdv]=risk[1][j].gain();
        log[Score]=(log[OldAdv]+log[NewAdv])*.5;
        log[Enabled]=enabled;log[Visits]=visits;log[Rows]=t.n;
        // Only now resolve the current event. The next invocation may replay it.
        if(next){
            for(int k=0;k<d;k++){
                r.target[k]=code(next[k]-x[k])*.25;
                r.local[k]=local[k];
            }
            if(matched){
                live.learn(t,j,d,2,r.target,pred+Shared*d,z,false);
                wide.learn(t,j,d,4,r.target,pred+Broad*d,zw,false);
                specialist[label].learn(t,j,d,2,r.target,pred+Expert*d,ze,false);
                if(alarm)second.learn(t,j,d,2,r.target,fresh,zs,false);
            }
            bank.write(j,r.target,d,i);
        }
        i++;
    }
};
}
extern "C" void route(int d,int forks,const int* bounds,const double* samples,
 const double* two,const double* four,const uint8_t* table,const int* labels,double* pred,double* log){
    context::Router initial(d,two,four,table);
    auto step=[&](context::Router& state,int i,int next){
        state.step(samples+i*d,next<0?nullptr:samples+next*d,labels[i],pred+i*M*d,log+i*context::Cols);
    };
    for(int i=0;i<bounds[0]-1;i++)step(initial,i,i+1);
    for(int b=0;b<forks;b++){
        context::Router branch=initial;
        step(branch,bounds[0]-1,bounds[b]);
        for(int i=bounds[b];i<bounds[b+1];i++)step(branch,i,i+1<bounds[b+1]?i+1:-1);
    }
}
