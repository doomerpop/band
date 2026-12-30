// Coupled time-domain solve, SI units. q and v are mass-normalized.
#include <math.h>
#include <stdlib.h>
void drum(int n,int steps,int hits,int span,double dt,const double *pars,const double *c,
          const int *start,const double *speed,const double *strike,double *trace,
          double *output,double *energy){
    const double mass=pars[0], K=pars[1],power=pars[2], restitution=pars[3],
                 gamma=pars[4],drag=pars[5],pad=pars[6];
    const double *co=c,*si=co+n,*wi=si+n,*stretch=wi+n,*air=stretch+n,
                 *felt=air+n,*top=felt+n,*bot=top+n,*gas=bot+n,*wall=gas+n,*wire=wall+n;
    double *q=calloc(2*n,sizeof(double)),*v=q+n;
    double air2=0,felt2=0;
    for(int i=0;i<n;i++){air2+=air[i]*air[i];felt2+=felt[i]*felt[i];}
    double felt_imp=felt2>0?-expm1(-pad*felt2*dt)/felt2:0;
    double vent_loss=0,pad_loss=0,deflection=0,vel=0,origin=0;
    int h=-1;
    for(int t=0;t<steps;t++){
        if(h+1<hits && start[h+1]==t){h++;vel=speed[h];}
        int k=h<0?span:t-start[h];
        double impulse=0;
        const double *b=strike+(h>=0?h:0)*n;
        if(k<span){
            double y=0,u=0;
            for(int i=0;i<n;i++){y+=q[i]*b[i];u+=v[i]*b[i];}
            if(k==0)origin=deflection=y;
            double delta=fmax(0,deflection-y);
            double force=K*pow(delta,power)*fmax(0,1+restitution*(vel-u));
            double *r=trace+(h*span+k)*6;
            r[0]=force;r[1]=deflection-origin;r[2]=vel;r[3]=y;r[4]=u;r[5]=delta;
            impulse=force*dt;
            vel-=impulse/mass;deflection+=dt*vel;
        }
        double port=0,pillow=0,strain=0;
        for(int i=0;i<n;i++){
            port+=air[i]*v[i];pillow+=felt[i]*v[i];strain+=stretch[i]*q[i]*q[i];
        }
        // The uniform port only couples to m=0. Two passive projections
        // split the orifice's quadratic resistance and local felt friction.
        double dv=air2>0?(port-port/(1+drag*fabs(port)*dt))/air2:0;
        vent_loss+=dv*(port-.5*air2*dv);
        double pad_speed=pillow-dv*pars[7],dp=pad_speed*felt_imp;
        pad_loss+=dp*(pad_speed-.5*felt2*dp);
        double change=gamma*strain;
        for(int i=0;i<n;i++){
            double a=q[i];
            double u=v[i]+impulse*b[i]-dv*air[i]-dp*felt[i]-dt*change*stretch[i]*a;
            q[i]=co[i]*a+si[i]*u;
            v[i]=co[i]*u-wi[i]*a;
        }
        if(output){
            double z=0,r=0,p=0,s=0,w=0;
            for(int i=0;i<n;i++){
                z+=top[i]*v[i];r+=bot[i]*v[i];p+=gas[i]*q[i];s+=wall[i]*v[i];w+=wire[i]*q[i];
            }
            double *o=output+t*7;
            o[0]=z;o[1]=r;o[2]=p;o[3]=s;o[4]=port;o[5]=w;o[6]=change;
        }
    }
    energy[0]=vent_loss;energy[1]=pad_loss;
    free(q);
}
