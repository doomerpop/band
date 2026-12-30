"""Linear body and neck models. SI internally, Hz for mode tables, mm for stage geometry."""
from functools import lru_cache
from math import pi,tau,sqrt
import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import eigsh
from instrument import describe
from dread import edge,depth
from tops import inside,curve,ric,hole

def cavity(area,volume,thickness):
    # Equivalent round aperture, end corrections for both sides.
    length=thickness+1.7*sqrt(area/pi)
    return 343/tau*sqrt(area/(length*volume))
def ric_air():
    p=np.mgrid[-200:201:2,320:850:2].reshape(2,-1).T
    opening=inside(p,curve(hole)).sum()*4.e-6
    block=(abs(p[:,0])<=36.5)&(abs(p[:,1]-621)<=175)
    volume=(inside(p,curve(ric))&~block).sum()*4.e-6*.0283
    return cavity(opening,volume,.007),opening,volume

def mobility(freq,hz,q,weight):
    # Unit mass modal velocity over force. The real part is the conductance.
    f=np.asarray(freq)[...,None]
    return np.sum((1j*f/tau)*weight/(hz**2-f**2+1j*f*hz/q),axis=-1)

class Electric:
    """Each row gives frequency, Q, peak mobility, signed bridge participation
    and a neck displacement envelope sampled at frets 0,3,6,9,12,17,22."""
    def __init__(self,rows):
        r=np.asarray(rows,float)
        self.freq,self.q,self.peak,self.b=r[:,:4].T
        self.inv_mass=tau*self.freq*self.peak/self.q
        self.shape=r[:,4:]
    def load(self,freq,fret,order,offset):
        pos=np.array([np.interp(fret,[0,3,6,9,12,17,22],v) for v in self.shape])
        # End forces on a string normal mode have equal sign for odd partials.
        signed=np.where(np.asarray(order)[...,None]%2,1.,-1.)
        d=pos+signed*self.b*(1+.12*offset/28.)
        return mobility(freq,self.freq,self.q,d*d*self.inv_mass)

@lru_cache(None)
def electric(name):
    # Centres and neck envelopes informed by Fleischer/Zwicker Figs. 43,44,49,50.
    # The original frequency plots are normalized. Absolute weights and Q are estimates.
    if name=='Burst':
        return Electric([
          (82,12,.005,.16,.19,.77,1,.91,.67,.40,.21),
          (206,21,.009,.11,1,.9,.68,.37,.15,-.16,-.22),
          (231,23,.007,-.09,.72,1,.87,.56,.21,-.15,-.24),
          (469,27,.006,.06,.35,.88,.77,.39,.13,-.19,-.21)])
    if name=='Strat':
        return Electric([
          (80,12,.0024,.19,.31,.61,.75,.71,.45,.24,.12),
          (186,19,.009,.06,.94,1,.78,.55,.27,.12,-.07),
          (207,22,.008,.11,1,.93,.70,.52,.29,.11,-.18),
          (253,21,.007,-.07,.72,.91,.97,.76,.53,.26,.06),
          (441,26,.005,.08,.64,.83,.70,.28,-.34,-.31,-.11),
          (463,29,.005,.03,.61,.77,.92,.69,.49,.14,-.14),
          (632,10,.002,.87,.22,-.12,-.31,-.05,.25,.15,.20)])
    if name!='Fireglo':raise ValueError(name)
    # Semi-hollow estimate. A neck cantilever with an effective flexural length,
    # two maple wings and an air port. Centre-block anchoring limits bridge motion.
    port,area,volume=ric_air()
    beam=1.8751**2/tau/.378**2*sqrt(11e9*.024**2/(12*635))
    wing=pi/2*sqrt(9.2e9*.0052**2/(12*650*(1-.31**2)))*(1/.187**2+1/.30**2)
    return Electric([
       (beam,11,.005,.13,1,.64,.37,.2,.07,0,0),
       (port,9,.0018,.79,.13,.14,.14,.11,.08,.04,.02),
       (wing,19,.0029,.82,-.20,-.25,-.23,-.10,.1,.25,.22),
       (beam*(4.694/1.8751)**2,24,.005,.11,-.84,.18,.69,.68,.41,.03,0),
       (wing*1.49,18,.002,.67,.1,-.27,-.24,-.12,.09,.28,.21)])

def derivative(grid,spacing,axis,opening):
    ids={tuple(pt):i for i,pt in enumerate(grid)}
    offsets=np.eye(2,dtype=int)[axis]*spacing
    rows=[];cols=[];vals=[]
    for i,pt in enumerate(grid):
        for sign in (-1,1):
            other=pt+sign*offsets;j=ids.get(tuple(other))
            if j is None and opening and np.linalg.norm(other-[0,510])<=50.8:continue
            rows.append(i);cols.append(i);vals.append(1.)
            if j is not None:rows.append(i);cols.append(j);vals.append(-1.)
    return csr_matrix((vals,(rows,cols)),shape=(len(grid),len(grid)))/(spacing*.001)**2

def plate(grid,spacing,back,braces):
    # Flexural stiffness in N m. Cross-grain and longitudinal curvature differ.
    h,rho,Ex,Ey=((.00265,810,1.48e9,15.1e9) if back else (.00294,423,.79e9,11.6e9))
    dx,dy=(derivative(grid,spacing,k,not back) for k in [0,1])
    dA=(spacing*.001)**2
    mass=np.full(len(grid),rho*h*dA)
    G=dx*sqrt(Ex*h**3/12)+dy*sqrt(Ey*h**3/12)
    K=G.T@G*dA
    # Rotational restraint at the glued perimeter. Mirrored ghost points
    # approximate zero normal slope at the kerfing. Free lip excluded.
    boundary=np.minimum(1,(dx+dy)@np.ones(len(grid))*(spacing*.001)**2)
    K+=diags(2*boundary*sqrt(Ex*Ey)*h**3/(12*dA))
    if not back:
        neck=(grid[:,1]<432)&(abs(grid[:,0])<36)
        K+=diags(neck*2.1e8*dA)
        mass+=neck*dA*3.7
        saddle=np.exp(-.5*((grid[:,0]/61)**4+((grid[:,1]-654)/16)**4))
        mass+=.037*saddle/saddle.sum()
        K+=dx.T@diags(44*dA*saddle)@dx
    # Negative mixed derivative for the oblique X-braces.
    ids={tuple(pt):i for i,pt in enumerate(grid)}
    corners=[(i,ids[tuple(pt+spacing*np.array([a,b]))],-a*b)
             for i,pt in enumerate(grid) for a in [-1,1] for b in [-1,1]
             if tuple(pt+spacing*np.array([a,b])) in ids]
    ii,jj,vv=zip(*corners)
    mixed=csr_matrix((vv,(ii,jj)),shape=G.shape)/(4*dA)
    for j,(a,b) in enumerate(braces):
        axis=np.subtract(b,a);extent=np.linalg.norm(axis);axis=axis/extent
        u=np.clip((grid-a)@axis,0,extent)
        dist=np.linalg.norm(grid-a-u[:,None]*axis,axis=1)
        profile=np.exp(-.5*(dist/(spacing*.71))**2)
        profile*=extent*.001/profile.sum()
        height=(.012 if back or j<2 else .009)*(.45+.55*np.sin(pi*u/extent)**.6)
        if not back and j<2:
            height*=1-.27*np.exp(-((u-.76*extent)/46)**2)
        mass+=425*.0088*height*profile
        H=dx*axis[0]**2+dy*axis[1]**2+2*axis[0]*axis[1]*mixed
        inertia=.0088*(height**3/12+.95*height*((height+h)/2)**2)
        K+=H.T@diags((.71 if back else .38)*11.6e9*inertia*profile)@H
    D=diags(mass**-.5)
    eig,U=eigsh(D@K@D,k=28 if back else 50,sigma=0,v0=np.random.default_rng(45).normal(size=len(grid)))
    f=np.sqrt(eig)/tau
    return f,D@U,float(mass.sum())

@lru_cache(None)
def acoustic(spacing=10):
    spec=describe('Martin')
    raw=np.mgrid[-210:211:spacing,350:890:spacing].reshape(2,-1).T
    rear=raw[inside(raw,edge())]
    x0,y0,r=spec['soundhole'];dA=(spacing*.001)**2
    grid=rear[np.linalg.norm(rear-[x0,y0],axis=1)>r]
    vol=float(np.sum(depth(rear[:,1])-8)*dA*.001)
    ft,U,mt=plate(grid,spacing,False,spec['brace'])
    fb,W,mb=plate(rear,spacing,True,[[[-w,y],[w,y]] for y,w in [(463,145),(554,143),(698,191),(776,173)]])
    nt,nb=len(ft),len(fb)
    aperture=pi*(r*.001)**2
    port=cavity(aperture,vol,.009)
    stiffness=1.205*343**2/vol
    # Mass-normalized volume change per modal coordinate, outward positive.
    c=np.r_[U.sum(axis=0)*dA*.75,W.sum(axis=0)*dA*.75,tau*port/sqrt(stiffness)]
    pressure=stiffness*np.outer(c,c)
    diag=np.r_[ft,fb,0.]
    rib=np.r_[c[:nt],-c[nt:-1],0.]
    K=np.diag((tau*diag)**2)+pressure+.93*stiffness*np.outer(rib,rib)
    ev,P=np.linalg.eigh(K)
    freq=np.sqrt(ev)/tau
    q=1/(P.T**2 @ (1/np.r_[np.minimum(51,20+.024*ft),np.minimum(50,19+.026*fb),14]))
    def footprint(x,y,wx,wy):
        a=np.exp(-.5*(((grid[:,0]-x)/wx)**2+((grid[:,1]-y)/wy)**2))
        return (a/a.sum())@U@P[:nt]
    B=np.array([footprint(w['saddle'][0],647,30,13) for w in spec['strings']])
    return dict(freq=freq,q=q,bridge=B,air=c[-1]*P[-1],front=(c[:nt]@P[:nt]),back=c[nt:-1]@P[nt:-1],
        near=footprint(8,548,72,105),internal=footprint(0,655,26,18),litres=vol*1000,port=port,
        top=ft,rear=fb,mt=mt,mb=mb,grid=grid,rear_grid=rear,U=U@P[:nt],W=W@P[nt:-1],
        air_coupling=c,stiffness=stiffness)

def endpoint_rates(g,w,e,states,modes,enabled=True):
    """Weak-load solution. Complex decay in 1/s. Order axes are partial, time.
    Z_s / transit time = T/L. Modal participation is squared before summing.
    """
    constant=all(p['hz']==states[0]['hz'] for p in states)
    rows=states[:1] if constant else states
    T=np.array([p['newtons'] for p in rows])
    L=np.array([p['length'] for p in rows])*.001
    if not enabled:return np.zeros((len(modes),1),complex)
    stiff=pi**3*1.98e11*(w['core']*.001)**4/(64*T*L**2)
    order=modes[:,None]
    freq=np.array([p['hz'] for p in rows])*order*np.sqrt((1+stiff*order**2)/(1+stiff))
    if g['name'].startswith('Martin'):
        a=acoustic()
        # Projection onto bridge-normal motion is estimated.
        y=.105*mobility(freq,a['freq'],a['q'],a['bridge'][6-w['course']]**2)
    else:
        y=electric(g['name']).load(freq,e['fret'],order,w['saddle'][0])
    return y*T/L

def integrated(rate,t):
    """Analytic integral of the piecewise linear 60 Hz rate."""
    if len(rate)==1:return rate[0]*t,rate[0]*(len(t)/48000)
    area=np.r_[0,np.cumsum(rate[1:]+rate[:-1])/120]
    n=np.arange(len(t))//800
    dt=(np.arange(len(t))%800)/48000
    return area[n]+dt*(rate[n]+30*dt*(rate[n+1]-rate[n])),area[-1]

def decay_ir(freq,q,t):
    """Mass-normalized velocity impulse kernel of a damped oscillator."""
    omega=tau*freq
    a=omega/(2*q);b=sqrt(omega*omega-a*a)
    return np.exp(-a*t)*(np.cos(b*t)-a/b*np.sin(b*t))

def radiation(a,sr=48000):
    # Distinct radiation and close sensing operators on shared eigenvectors.
    t=np.arange(sr//2)/sr
    kernels=np.array([decay_ir(f,q,t) for f,q in zip(a['freq'],a['q'])])
    # Finite baffle and mic distance. Near-field pickup retains more phase detail.
    near=a['near']*.044
    room=a['front']+.33*a['back']+a['air']+near
    under=a['internal']*.063+.12*a['air']
    def impulse(projection):
        residues=a['bridge']*projection[None,:]
        return (residues@kernels)/sr
    return impulse(room),impulse(under)

def stratocaster():
    # 25.5-inch instrument with .010-.046 strings.
    from math import dist
    from instrument import crown
    g=describe('Burst')
    L=25.4*25.5
    g.update(name='Strat',nut_width=42.,scale=L,radius=305.,
             frets=[L*(1-2**(-i/12)) for i in range(22)])
    for i,w in enumerate(g['strings']):
        w['id']=w['id'].replace('Burst','Strat')
        x=(i-2.5)*7.05;b=(i-2.5)*11.05
        w['nut']=[x,0,crown(g,x)+.30+w['diameter']/2]
        w['saddle']=[b,w['saddle'][1]+L-628.65,crown(g,b)+3.4-.17*i+w['diameter']/2]
        w['newtons']=w['kg_m']*(2*w['hz']*dist(w['nut'],w['saddle'])*.001)**2
    # Bridge and neck are the two available channels. Use only bridge for tests.
    for pk,s,ohm,henry in zip(g['pickups'],(488,606),(5940,6560),(2.57,2.97)):
        pk.update(s=s,rows=[s],resistance=ohm,henry=henry,volume_ohms=250000,pots=1)
    return g

@lru_cache(None)
def pickup_response(model,fret,offset,stop,saddle,pickup):
    """Relative pickup velocity = interpolated endpoint velocity − motion of mount."""
    modes=electric(model)
    neck=np.array([np.interp(fret,[0,3,6,9,12,17,22],s) for s in modes.shape])
    bridge=modes.b*(1+.12*offset/28)
    # Assume a rigid mount in the local bridge block. Uniform translation cancels.
    relative=(neck-bridge)*(saddle-pickup)/(saddle-stop)
    t=np.arange(14400)/48000
    impulse=np.array([decay_ir(f,q,t) for f,q in zip(modes.freq,modes.q)])
    return np.array([(relative*modes.inv_mass*shape)@impulse/48000 for shape in [bridge,neck]])
