// SI. Mass-normalized modes. Exact free rotation and split impulses.
#include <math.h>
#include <stdlib.h>
#include <string.h>
void contact(int N,int M,double dt,double mass,double vi,double K,double p,double loss,
             double* modes,double* state,double* out){
 double *x=state,*v=x+M;
 double z=0,w=vi;
 for(int i=0;i<M;i++) z+=x[i]*modes[4*i];
 double z0=z;
 for(int j=0;j<N;j++){
    double y=0,u=0;
    for(int i=0;i<M;i++){y+=x[i]*modes[4*i];u+=v[i]*modes[4*i];}
    double d=fmax(0,z-y);
    double f=K*pow(d,p)*fmax(0,1+loss*(w-u));
    double *r=out+6*j;
    r[0]=f;r[1]=z-z0;r[2]=w;r[3]=y;r[4]=u;r[5]=d;
    double a=f*dt;
    for(int i=0;i<M;i++){
       double* m=modes+i*4;
       double xi=x[i],vi=v[i]+m[0]*a;
       x[i]=m[1]*xi+m[2]*vi;
       v[i]=m[1]*vi-m[3]*xi;
    }
    w-=a/mass;z+=dt*w;
 }
}
// Unilateral snare contacts. Each wire section follows a moving lower skin,
// excites the next section through tension and loses energy in each collision.
void snare(int n,double dt,double* skin,double* props,double* out){
 double u[20][11]={0},v[20][11]={0};
 double z=0, speed=0, basis[11]={0};
 // The supplied field is the unloaded lower head. A shared, damped
 // compliance coordinate carries the reaction from all 180 contacts.
 for(int j=1;j<=9;j++)basis[j]=sin(.3141592653589793*j);
 const double node_kg=2.8e-5, mass=.021, omega=2*M_PI*324.;
 for(int t=0;t<n;t++){
    double total=0, reaction=0;
    double skin_v=(skin[t]-(t?skin[t-1]:0))/dt;
    for(int i=0;i<20;i++){
       double a=props[i*3],bias=props[i*3+1],w=props[i*3+2];
       for(int j=1;j<=9;j++){
          double q=(skin[t]+z)*basis[j];
          double overlap=q-u[i][j]-bias;
          double approach=(skin_v+speed)*basis[j]-v[i][j];
          double hit=fmax(0,overlap)*w*fmax(0,1+.16*approach);
          double force=hit+(u[i][j+1]+u[i][j-1]-2*u[i][j])*a;
          v[i][j]=.99959*v[i][j]+dt*force;
          total+=hit;
          reaction+=basis[j]*hit;
       }
       for(int j=1;j<=9;j++) u[i][j]+=dt*v[i][j];
    }
    speed+=dt*(-omega*omega*z-135*speed-reaction*node_kg/mass);
    z+=dt*speed;
    out[t]=total;
 }
}
// Ring mass-normalized resonances in parallel, with frequency-dependent loss.
void ring(int N,int M,double* co,double* si,double* x,double* v,double* output){
 for(int j=0;j<N;j++){
    double y=0;
    for(int i=0;i<M;i++){
       double a=x[i],b=v[i]; y+=a;
       x[i]=co[i]*a+si[i]*b;
       v[i]=co[i]*b-si[i]*a;
    }
    output[j]=y;
 }
}

// Continuous cymbal state at 96 kHz. Coordinates are omega*q and qdot,
// so an orthogonal transform preserves their combined modal energy.
void flex(int steps, int n, int count, int span, int pads, int top, int az, double strength,
          const int* starts, const double* loads, const double* drive,
          const double* coeff, const double* patches, const double* gap,
          double* out, double* stats) {
    double* x=calloc(2*n,sizeof(double)),*v=x+n;
    const double *co=coeff,*si=co+n,*mic=si+n,*strain=mic+n,*shut=strain+n;
    // Rim basis factorization. Each mode uses only two angular coefficients.
    const double *bc=patches, *bs=bc+n, *inv=bs+n, *ord=inv+n, *table=ord+n;
    double *scratch=calloc(3*az+3*pads+1,sizeof(double));
    double *q=scratch, *w=q+az, *imp=w+az;
    double *height=imp+az,*speed=height+pads,*load=speed+pads;
    int event=0;
    double remaining=0, supplied=0, transferred=0, peak=0;
    for(int j=0;j<steps;j++){
        while(event<count && starts[event]+span<=j)event++;
        if(event<count && j>=starts[event]){
            double impulse=loads[event*span+j-starts[event]];
            for(int i=0;i<n;i++){
                double dv=drive[event*n+i]*impulse;
                supplied+=dv*(v[i]+.5*dv);
                v[i]+=dv;
            }
        }
        if(pads){
            // Project a continuous rim to angular Fourier coefficients.
            // Use a common instant for all contacts to avoid directional bias.
            memset(scratch,0,(3*az+2*pads)*sizeof(double));
            for(int i=0;i<n;i++){
                int m=(int)ord[i];
                q[m]+=x[i]*inv[i]*bc[i];q[m+1]+=x[i]*inv[i]*bs[i];
                w[m]+=v[i]*bc[i];w[m+1]+=v[i]*bs[i];
            }
            for(int m=0;m<az;m++){
                double a=q[m],b=w[m];
                const double* row=table+pads*m;
                for(int p=0;p<pads;p++){
                    height[p]+=a*row[p];speed[p]+=b*row[p];
                }
            }
            double total=0;
            for(int p=0;p<pads;p++){
                double force=fmax(0.,height[p]-gap[j])*(900000./pads)*fmax(0,1+.17*speed[p]);
                load[p]=force/96000;total+=force;
            }
            transferred+=total/96000;
            peak=fmax(peak,total);
            if(total>0){
                for(int m=0;m<az;m++){
                    const double* row=table+pads*m;
                    double sum=0;
                    for(int p=0;p<pads;p++)sum+=load[p]*row[p];
                    imp[m]=sum;
                }
                for(int i=0;i<n;i++){
                    int m=(int)ord[i];
                    v[i]-=imp[m]*bc[i]+imp[m+1]*bs[i];
                }
            }
        }
        double y=0, mod[2]={0};
        double clamp=pads?fmax(0.,1.-gap[j]/.0012):0;
        for(int i=0;i<n;i++){
            double a=x[i],b=v[i];
            double scale=1.-clamp*shut[i];
            x[i]=scale*(co[i]*a+si[i]*b);
            v[i]=scale*(co[i]*b-si[i]*a);
            y+=mic[i]*v[i];mod[i>=top]+=x[i]*strain[i];
        }
        // Reduced geometric mode mixing driven by strain. Neighbouring
        // frequency bands exchange velocity in energy-preserving pairs.
        for(int layer=0;layer<(pads?2:1) && strength!=0;layer++){
            int lane=j%4, stride=(int[]){32,64,104,152}[lane];
            double u=strength*mod[layer];
            double z=.5*u/sqrt(1.+u*u*30.);
            double cs=(1.-z*z)/(1.+z*z),sn=2*z/(1.+z*z);
            for(int k=(layer?top:0)+lane*8;k+2*stride<=(layer?n:top);k+=2*stride){
                sn=-sn;
                for(int i=k;i<k+stride;i++){
                    double a=v[i],b=v[i+stride];
                    v[i]=cs*a+sn*b;v[i+stride]=cs*b-sn*a;
                }
            }
        }
        out[j]=y;
        if(!(j%96)){
            double e=0;
            for(int i=0;i<n;i++)e+=x[i]*x[i]+v[i]*v[i];
            stats[4+j/96]=e*.5;
        }
    }
    for(int i=0;i<n;i++)remaining+=.5*(v[i]*v[i]+x[i]*x[i]);
    stats[0]=supplied;stats[1]=remaining;stats[2]=transferred;stats[3]=peak;
    free(x);free(scratch);
}
