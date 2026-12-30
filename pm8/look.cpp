// One current local prediction changes both the forecast and the bid for evidence.
#include "duplex.cpp"
namespace Look {
using namespace Duplex;
extern "C" Tree* begin133(int d,const Map* A,Row* w,Stat* e,double* h,Vec* v,Moments* m,const Down* R){
    return new Tree(d,A,w,e,h,v,m,R);
}
extern "C" void end133(Tree* tree){delete tree;}
double gain(Stat s){return s[1]>0?std::clamp(s[0]/s[1],0.,4.):0.;}
extern "C" double live133(Tree* slow,int offset,int mode,int n,const double* data,const double* coin,
    const Map* T,Row* weights,Stat* est,double* history,Vec* prev,Moments* mom,const Down* R,
    double* state,double* last,Stat* cv,const double* wire,double* record,double* trace){
    Tree fast(n,T,weights,est,history,prev,mom,R);Credit C(fast);
    auto x=state,value=x+n,delta=value+n,pending=delta+n,var=pending+n;
    vector<double> z(4*n);vector<Stat> sums(n/2);
    for(int t=0;t<512;t++){
        int a=offset+t/32;
        fast.predict(t,x);
        if(t%32==0){
            C.blocks(nullptr);slow->predict(a,last);
            std::fill(z.begin(),z.end(),0.);
            std::fill(sums.begin(),sums.end(),Stat{});
            if(trace)std::copy_n(slow->p.data(),4*n,trace+(t/32)*8*n);
        }
        auto u=record+t*12*n,p=u+n,y=p+n,mask=y+n,f=mask+n,g=f+n,v=g+n,bid=v+n,
            variance=bid+n,outside=variance+n,inside=outside+n,changed=inside+n;
        std::copy_n(x,n,u);
        for(int j=0;j<n;j++){
            int i=j/4,b=j%4;
            p[j]=std::clamp(fast.p[j],-1.,1.);
            g[j]=gain(cv[2*i]);v[j]=0;
            inside[j]=changed[j]=0;
            for(int k=0;k<4;k++){
                v[j]+=.5*slow->p[4*j+k]*u[4*i+k];
                double d=C.D[i][k][b];
                int l=16*i+4*k+b;
                double q=mode==1?0.:mode==2?.5*gain(cv[2*i+1])*last[l]:
                         .5*g[j]*slow->p[mode==3?(l^1):l];
                inside[j]+=sq(d);changed[j]+=sq(d+q);
            }
            outside[j]=std::max(0.,C.G[i][b][b]-inside[j]);
            f[j]=std::clamp(p[j]+g[j]*v[j],-1.,1.);
            variance[j]=var[j];
            bid[j]=mode==4?0.:mode==5?value[j]:mode==6?wire[t*n+j]:var[j]*(outside[j]+changed[j]);
        }
        for(int j=0;j<n;j+=2){
            double prob=bid[j]==bid[j+1]?.5:(bid[j]>bid[j+1]?.75:.25);
            mask[j]=coin[t*n/2+j/2]<prob;mask[j+1]=1-mask[j];
        }
        for(int j=0;j<n;j++){
            if(pending[j])value[j]+=(sq(delta[j])*outside[j]-value[j])/32;
            x[j]=mask[j]?data[t*n+j]:p[j];
            delta[j]=x[j]-p[j];pending[j]=mask[j];
            if(mask[j]){
                var[j]+=(sq(delta[j])-var[j])/32;
                double q=0;
                for(int k=0;k<4;k++){
                    z[4*j+k]+=(delta[j]/16.)*u[4*(j/4)+k];
                    q+=.5*last[4*j+k]*u[4*(j/4)+k];
                }
                for(int l=0;l<2;l++){
                    auto &s=sums[2*(j/4)+l];double w=l?q:v[j];
                    s[0]+=delta[j]*w;s[1]+=sq(w);
                }
            }
        }
        fast.observe(t,x);
        if(t%32==31){
            if(trace)std::copy_n(z.data(),4*n,trace+(t/32)*8*n+4*n);
            for(int i=0;i<n/2;i++)for(int k=0;k<2;k++)cv[i][k]=.75*cv[i][k]+sums[i][k];
            slow->observe(a,z.data());std::copy_n(z.data(),4*n,last);
        }
        // Evaluation only. Record is never read on another tick.
        std::copy_n(data+t*n,n,y);
    }
    return std::max(fast.worst,slow->worst);
}
// Side is encoded as 0/1 plus 2 on the first eight ticks. Sentinel −1 excludes access.
extern "C" void score133(int n,const double* record,const int* regions,const signed char* side,
                          double* score,double* prior){
    for(int t=0;t<512;t++){
        auto u=record+t*12*n,p=u+n,y=p+n,mask=y+n,f=mask+n;
        for(int j=0;j<n;j++){
            int r=regions[j];auto s=score+8*r;
            double loss=sq(y[j]-f[j]);
            s[0]+=loss;s[1]+=(1-mask[j])*loss;s[2]+=sq(y[j]-p[j]);s[3]++;
            int a=side[t*n/4+j/4];
            if(a>=0 && (r==1||r==3)){
                double hit=prior[4*(j/4)+(a%2)];
                s[4]+=hit;s[5]++;
                auto b=score+8*(5+2*(r==3)+(a<2));
                b[0]+=loss;b[1]+=(1-mask[j])*loss;b[2]+=sq(y[j]-p[j]);b[3]++;
                b[4]+=hit;b[5]++;
            }
        }
        std::copy_n(mask,n,prior);
    }
}
}
