// Common unit for all positions on a ring. Learner inputs are signed observations and the last incoming bit.
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
using Four = std::array<double,4>;
struct Unit {
    Four sum{},count{},preference{},forecast{};
    Four ds{},dc{},dp{};
    int last=1, output[4]{};
};
struct Frame {
    int key,gate;
    double immediate,returned;
};
enum Mode {Return,Near,Sealed,Fixed,Positive,Shift,Private,Direct,Wired};
extern "C" void ring(int n,int blocks,int mode,const signed char *x,const signed char *tie,
                      const signed char *shortcut,const signed char *route,
                      double *loss,signed char *codes,double *sample,double *check){
    // shortcut and route are non-null only for the corresponding informed control.
    std::vector<Unit> state(n);
    std::vector<Frame> trace(64*n);
    std::vector<int> arriving(n,1);
    for(int b=0;b<blocks;b++){
        for(int i=0;i<n;i++){
            Unit& u=state[i];
            u.ds={};u.dc={};u.dp={};
            int mask=0;
            for(int k=0;k<4;k++){
                u.forecast[k]=u.sum[k]/(1.+u.count[k]);
                const int key=(mode==Sealed ? k&2 : k);
                double v=mode==Fixed?0:u.preference[key];
                int action=v==0?tie[4*i+key]:(v>0?1:-1);
                if(mode==Wired){
                    int op=route[b*n+i],own=k>=2?1:-1,h=k%2?1:-1;
                    action=op==0?own:op==1?h:op==2?own*h:1;
                }
                if(mode==Private||mode==Direct) action=1;
                u.output[k]=action;
                if(action>0)mask|=1<<k;
            }
            codes[b*n+i]=mask;
            if(check)for(int k=0;k<4;k++){
                check[((b*n+i)*4+k)*2]=u.forecast[k];
                check[((b*n+i)*4+k)*2+1]=u.preference[k];
            }
            loss[b*n+i]=0;
        }
        for(int t=0;t<64;t++){
            int a=(b*64+t)*n;
            for(int i=0;i<n;i++){
                int prev=i?i-1:n-1;
                arriving[i]=mode==Direct?shortcut[a+i]:state[prev].last;
            }
            for(int i=0;i<n;i++){
                Unit& u=state[i];
                int lo=x[a+i]>0?2:0;
                int k=lo+(arriving[i]>0);
                Frame& f=trace[t*n+i];
                f.key=k;
                f.gate=(u.output[lo+1]-u.output[lo])/2;
                u.last=u.output[k];
                const double guess=u.forecast[k];
                double y=x[a+n+i],e=y-guess;
                double minus=y-u.forecast[lo],plus=y-u.forecast[lo+1];
                f.immediate=minus*minus-plus*plus;
                u.dc[k]+=1;
                u.ds[k]+=y;
                loss[b*n+i]+=e*e;
                if(i==0){
                    sample[3*(64*b+t)]=guess;
                    sample[3*(64*b+t)+1]=arriving[i];
                    sample[3*(64*b+t)+2]=u.last;
                }
            }
        }
        // A scalar returned along the same edge. No updated tables enter an ongoing audit.
        for(int t=63;t>=0;t--)for(int i=0;i<n;i++){
            Frame& f=trace[t*n+i];
            int j=i+1<n?i+1:0;
            double following=t==63?0:trace[(t+1)*n+j].returned;
            int mult=mode==Near?0:mode==Positive?1:f.gate;
            f.returned=f.immediate+mult*following;
        }
        for(int i=0;i<n;i++){
            Unit& u=state[i];
            int j=i+1<n?i+1:0;
            if(mode!=Fixed && mode!=Direct && mode!=Wired && mode!=Private)
                for(int t=0;t<63;t++){
                    int next=mode==Shift?(t+1+32)%64:t+1;
                    int key=trace[t*n+i].key;
                    if(mode==Sealed)key&=2;
                    u.dp[key]+=trace[next*n+j].returned;
                }
            for(int k=0;k<4;k++){
                u.sum[k]=.9*u.sum[k]+u.ds[k];
                u.count[k]=.9*u.count[k]+u.dc[k];
                u.preference[k]=.9*u.preference[k]+u.dp[k];
            }
        }
    }
}
