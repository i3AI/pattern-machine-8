// Local scattering of one private observation and a transmitted vector.
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
using namespace std;
constexpr int N=16,B=64;
enum Mode{Orth,Linear,Fixed,Local,Rows,Parallel};
template<int D> using Vec=array<double,D>;
template<int D> using Mat=array<Vec<D>,D>;
inline double limit(double v){return max(-.5,min(.5,v));}
template<int D> void rotate_map(Mat<D>& q, Mat<D>& g, int mode){
    double len=0;
    for(auto &r:g) for(double v:r) len+=v*v;
    double scale=.2/max(double(B),2*sqrt(len));
    if(mode==Rows){
        for(int i=0;i<D;i++){
            double sq=0;
            for(int j=0;j<D;j++){
                q[i][j]+=scale*g[i][j];
                sq+=q[i][j]*q[i][j];
            }
            for(double &v:q[i])v/=sqrt(sq);
        }
        return;
    }
    Mat<D> L{},R=q;
    for(int i=0;i<D;i++) {
        L[i][i]=1;
        for(int j=0;j<i;j++){
            double s=0;
            for(int k=0;k<D;k++)s+=g[i][k]*q[j][k]-q[i][k]*g[j][k];
            s*=scale*.5;
            L[i][j]=-s; L[j][i]=s;
            for(int k=0;k<D;k++){
                R[i][k]+=s*q[j][k];R[j][k]-=s*q[i][k];
            }
        }
    }
    // I minus a skew matrix has positive definite symmetric part.
    for(int j=0;j<D;j++){
        double norm=1/L[j][j];
        for(int k=0;k<D;k++){L[j][k]*=norm;R[j][k]*=norm;}
        for(int i=0;i<D;i++)if(i!=j){
            double z=L[i][j];
            for(int k=0;k<D;k++){L[i][k]-=z*L[j][k];R[i][k]-=z*R[j][k];}
        }
    }
    q=R;
}
template<int D> struct Frame{ Vec<D> in,out; double guard; };
template<int D> inline double emit(const Mat<D>& Q, const Vec<D>& input, Vec<D>& output,int mode){
    for(int i=0;i<D;i++){
        double a=0;
        for(int j=0;j<D;j++)a+=Q[i][j]*input[j];
        output[i]=a;
    }
    if(mode==Rows){
        double sq=0;
        for(int i=1;i<D;i++)sq+=output[i]*output[i];
        if(sq>9*(D-1)){
            double scale=3*sqrt((D-1.)/sq);
            for(int i=1;i<D;i++)output[i]*=scale;
            return scale;
        }
    }
    return 1.;
}
template<int D,int P> struct Unit{
    Mat<D> Q[P][2],g[P][2];
    Vec<D> prev[P],down[P];
    double a[P],da[P],bias,db;
};
template<int D,int P> void loop(int mode,int nb,const double*x,const double*init,const signed char*which,
              double* loss,double* stats,double* eff,double* out,double* full){
    using U=Unit<D,P>;
    vector<U> state(N);
    vector<Frame<D>> buf(B*N*P);
    double pred[B*N],inc=1./sqrt(P);
    auto frame=[&](int t,int i,int j)->Frame<D>&{return buf[(t*N+i)*P+j];};
    for(int i=0;i<N;i++)for(int j=0;j<P;j++){
        U& u=state[i];
        for(int r=0;r<D;r++)for(int c=0;c<D;c++){
            u.Q[j][0][r][c]=u.Q[j][1][r][c]=init[((i*P+j)*D+r)*D+c];
        }
        u.a[j]=.1;
    }
    for(int b=0;b<nb;b++){
        const double* data=x+b*B*N;
        for(int i=0;i<N;i++){
            U& u=state[i];u.db=0;
            double* s=stats+(b*N+i)*4;
            s[1]=u.bias;
            for(int j=0;j<P;j++){
                u.g[j][0]={};u.g[j][1]={};u.da[j]=0;u.down[j]={};
                s[0]+=u.a[j]*u.a[j]/P;
                for(int r=0;r<D;r++)for(int c=0;c<D;c++){
                    double d=u.Q[j][0][r][c]-u.Q[j][1][r][c];
                    s[2]+=d*d/(P*D);
                }
                if(full){
                    int idx=((b*N+i)*P+j)*(2*D*D+2);
                    for(int h=0;h<2;h++)for(int r=0;r<D;r++)for(int c=0;c<D;c++)
                        full[idx+(h*D+r)*D+c]=u.Q[j][h][r][c];
                    full[idx+2*D*D]=u.a[j];full[idx+2*D*D+1]=u.bias;
                }
            }
        }
        for(int t=0;t<B;t++){
            for(int i=0;i<N;i++){
                U& u=state[i];
                int k=t*N+i,src=(i+N-1)%N,h=mode==Linear?0:data[k]>=0;
                double p=u.bias,z=0;
                for(int j=0;j<P;j++){
                    auto& f=frame(t,i,j);
                    f.in=t?frame(t-1,src,j).out:state[src].prev[j];
                    f.in[0]=data[k];
                    f.guard=emit<D>(u.Q[j][h],f.in,f.out,mode);
                    stats[(b*N+i)*4+3]+=(f.guard<1);
                    p+=inc*u.a[j]*f.out[0];
                    z+=inc*f.out[0];
                }
                pred[k]=p;
                if(i==0||i==6||i==5){
                    int j=i==0?0:(i==6?1:2);
                    out[((b*B+t)*3+j)*2]=p;
                    out[((b*B+t)*3+j)*2+1]=z;
                }
            }
            if(which[b*B+t]!=-2)for(int i=0;i<N;i++){
                double e=data[(t+1)*N+i]-pred[t*N+i];
                loss[b*N+i]+=e*e;
            }
            // Observer interventions. Predictions and future states are never altered.
            int sel=which[b*B+t];
            if(t>=8 && sel>=0){
                for(int test=0;test<3;test++){
                    int dst=test==2?6:0, lag=test==2?2:(test==0?sel:15-sel);
                    double* e=eff+(b*3+test)*6;
                    double dp=0;
                    for(int j=0;j<P;j++){
                        Vec<D> alt{};
                        double budget=0,seen=0;
                        for(int l=lag;l>=0;l--){
                            int addr=(dst+N-l)%N;
                            U& u=state[addr];
                            auto& f=frame(t-l,addr,j);
                            Vec<D> a=l==lag?f.in:alt;
                            a[0]=l==lag?-f.in[0]:f.in[0];
                            if(!l)for(int r=1;r<D;r++){
                                double w=a[r]-f.in[r];e[1]+=w*w;
                            }
                            int h=mode==Linear?0:a[0]>=0;
                            emit<D>(u.Q[j][h],a,alt,mode);
                            if(l==lag)for(int r=1;r<D;r++){
                                double w=alt[r]-f.out[r];budget+=w*w;
                            }
                            if(l<lag){
                                double w=alt[0]-f.out[0];
                                seen+=w*w;
                                if(!l){
                                    e[2]+=w*w;
                                    dp+=inc*u.a[j]*w;
                                }
                            }
                        }
                        auto& f=frame(t,dst,j);
                        for(int r=1;r<D;r++){double w=alt[r]-f.out[r];seen+=w*w;}
                        e[0]+=budget;e[5]=max(e[5],abs(budget-seen));
                    }
                    double err=pred[t*N+dst]-data[(t+1)*N+dst];
                    e[3]+=dp*dp;e[4]+=dp*(2*err+dp);
                }
            }
        }
        for(int t=B-1;t>=0;t--)for(int i=0;i<N;i++){
            U& u=state[i];
            int k=t*N+i,h=mode==Linear?0:data[k]>=0;
            double err=data[k+N]-pred[k];
            u.db+=err;
            for(int j=0;j<P;j++){
                auto& f=frame(t,i,j);
                if(t==B-1)u.prev[j]=f.out;
                u.da[j]+=inc*f.out[0]*err;
                if(mode==Fixed)continue;
                Vec<D> e=u.down[j];
                e[0]=inc*u.a[j]*err;
                if(f.guard<1){
                    double dot=0;
                    for(int r=1;r<D;r++)dot+=e[r]*f.out[r];
                    for(int r=1;r<D;r++)e[r]=f.guard*(e[r]-f.out[r]*dot/(9*(D-1)));
                }
                for(int r=0;r<D;r++)for(int c=0;c<D;c++)u.g[j][h][r][c]+=e[r]*f.in[c];
                if(mode!=Local){
                    // Store into a separate time slice below, never overwrite the current one.
                    for(int c=1;c<D;c++){
                        double v=0;
                        for(int r=0;r<D;r++)v+=u.Q[j][h][r][c]*e[r];
                        f.in[c]=v;
                    }
                }
            }
            if(i==N-1 && mode!=Local && mode!=Fixed){
                for(int s=0;s<N;s++)for(int j=0;j<P;j++)
                    state[s].down[j]=frame(t,(s+1)%N,j).in;
            }
        }
        for(auto& u:state){
            u.bias+=.2*limit(u.db/B);
            for(int j=0;j<P;j++){
                u.a[j]+=.2*limit(u.da[j]/B);
                if(mode!=Fixed)for(int h=0;h<(mode==Linear?1:2);h++)
                    rotate_map<D>(u.Q[j][h],u.g[j][h],mode);
                if(mode==Linear)u.Q[j][1]=u.Q[j][0];
            }
        }
    }
}
extern "C" void scatter(int w,int mode,int nb,const double*x,const double*init,const signed char*which,
                         double*loss,double*stats,double*eff,double*out,double*full){
#define GO(d,p) loop<d,p>(mode,nb,x,init,which,loss,stats,eff,out,full)
    if(mode==Parallel){if(w==2)GO(2,2);else GO(2,8);}
    else if(w==2)GO(3,1);else GO(9,1);
}
