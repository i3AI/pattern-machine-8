// One private forecast and one outgoing recurrent state per unit.
#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
using V = std::array<double,3>;
using Row = std::array<double,11>;
static V normalize(V v, int mode) {
    if(mode==6) v[1]=0;
    if(mode==7) v[2]=0;
    double r=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    for(double& u:v) u/=r;
    return v;
}
static double bound(double x){return std::max(-1.,std::min(1.,x));}
static double emit(const V& v,double x,double p,double m){
    return std::tanh(v[0]*x+v[1]*p+v[2]*m);
}
extern "C" void population(int n,int tmax,int mode,const double* data,
        const int* edge,const double* initial,const double* noise,const int* perm,
        double* loss,double* example,double* log){
    const bool trials=mode<=1 || mode>=6;
    const int h=mode==5 ? 3 : mode==4 ? 11 : 7;
    std::vector<Row> w(n,Row{});
    std::vector<V> v(n),q(n);
    std::vector<double> m(n),alt(n),p(n),gain(n),mag(n),step(n);
    for(int i=0;i<n;i++)
        v[i]=normalize({initial[i*3],initial[i*3+1],initial[i*3+2]},mode);
    for(int b=0;b*64<tmax-1;b++){
        if(trials) for(int i=0;i<n;i++){
            V a=v[i];
            for(int j=0;j<3;j++) a[j]+=.25*noise[(b*n+i)*3+j];
            q[i]=normalize(a,mode);
            alt[i]=m[i];
            gain[i]=mag[i]=0;
        }
        for(int t=b*64;t<std::min((b+1)*64,tmax-1);t++){
            const double* x=data+t*8;
            for(int i=0;i<n;i++){
                double z=x[i%8];
                if(mode==4) alt[i]=.8*alt[i]+.2*z;
                else if(trials) alt[i]=emit(q[i],z,p[i],alt[i]);
                m[i]=mode>=3 && mode<=5 ? z : emit(v[i],z,p[i],m[i]);
            }
            double avg[8]={};
            double sq=0;
            for(int i=0;i<n;i++){
                int f=i%8;
                Row a={1.,x[f],t?x[f-8]:0.};
                const int* peer=edge+4*i;
                if(h>3)for(int j=0;j<4;j++){
                    a[3+j]=m[peer[j]];
                    if(h==11)a[7+j]=alt[peer[j]];
                }
                double raw=0,norm=1;
                for(int j=0;j<h;j++){
                    raw+=a[j]*w[i][j]; norm+=a[j]*a[j];
                }
                p[i]=bound(raw);
                avg[f]+=p[i];
                // All messages were fixed before any target entered this loop.
                const double y=x[f+8], e=y-p[i];
                sq+=e*e;
                if(trials)for(int j=0;j<4;j++){
                    int k=peer[j];
                    double r=y-bound(raw+w[i][3+j]*(alt[k]-m[k]));
                    double d=e*e-r*r;
                    gain[k]+=d; mag[k]+=std::abs(d);
                }
                if(!i){
                    example[2*t]=p[0];
                    example[2*t+1]=m[0];
                }
                double rate=.12*(y-raw)/norm;
                for(int j=0;j<h;j++)w[i][j]+=rate*a[j];
            }
            double mix=0;
            for(int f=0;f<8;f++){
                double e=x[f+8]-avg[f]*8/n;
                mix+=e*e;
            }
            loss[2*t]=sq/n;
            loss[2*t+1]=mix/8;
        }
        if(trials){
            for(int i=0;i<n;i++)step[i]=gain[i]/(mag[i]+1e-12);
            for(int i=0;i<n;i++){
                double s=step[mode==1?perm[b*n+i]:i];
                if(mode==0){
                    double* z=log+(b*n+i)*5;
                    for(int j=0;j<3;j++)z[j]=v[i][j];
                    z[3]=gain[i];z[4]=mag[i];
                }
                V u=v[i];
                for(int j=0;j<3;j++)u[j]+=s*(q[i][j]-v[i][j]);
                v[i]=normalize(u,mode);
            }
        }
    }
}
