// Modal impulse splitting at the contact rate. SI throughout, except the felt law uses mm.
#include <math.h>
#include <stdlib.h>

void hit(int steps,int wires,int modes,double dt,double speed,double mass,double modal_mass,
         double exponent,double stiffness,double loss,double shift,const double *omega,
         const double *window,const double *slope,double *trace,double *state){
    const int n=wires*modes;
    double *q=state,*v=state+n;
    double *trig=calloc(3*n,sizeof(double)),*co=trig,*si=trig+n,*wi=trig+2*n;
    for(int i=0;i<n;i++){
        co[i]=cos(omega[i]*dt);
        si[i]=sin(omega[i]*dt)/omega[i];
        wi[i]=sin(omega[i]*dt)*omega[i];
    }
    double h=0, vh=speed;
    for(int j=0;j<steps;j++){
        double *row=trace+j*10;
        double total=0, load=0;
        for(int l=0;l<wires;l++){
            int k=l*modes;
            double disp=0,vel=0;
            for(int i=k;i<k+modes;i++){
                disp+=q[i]*window[i];
                vel+=v[i]*window[i];
                load+=q[i]*slope[i];
            }
            double delta=fmax(0,h-disp);
            double factor=(l==0 && wires>1)?1-shift:1;
            // Dissipative compression/restitution. Never pull a separating string.
            double force=factor*stiffness/wires*pow(delta*1000,exponent)*fmax(0,1+loss*(vh-vel));
            row[l]=force;row[3+l]=delta;
            total+=force;
            double kick=dt*force/modal_mass;
            for(int i=k;i<k+modes;i++){
                double oldq=q[i], newv=v[i]+kick*window[i];
                q[i]=co[i]*oldq+si[i]*newv;
                v[i]=co[i]*newv-wi[i]*oldq;
            }
        }
        row[6]=h;row[7]=vh;row[8]=load;row[9]=total;
        vh-=dt*total/mass;
        h+=dt*vh;
    }
    free(trig);
}
// Render the modal continuation with independent poles. A single accumulation buffer per event.
void ring(int size,int modes,const double *co,const double *rsq,const double *initial,
          const double *second,double *audio){
    for(int i=0;i<modes;i++){
        double x=initial[i],y=second[i],a=co[i],b=rsq[i];
        if(fabs(x)+fabs(y)<1.e-10)continue;
        audio[0]+=x;audio[1]+=y;
        for(int j=2;j<size;j++){
            double z=a*y-b*x;
            audio[j]+=z;x=y;y=z;
        }
    }
}
