import numpy as np
from scipy import signal as sp
from gestures import *
def cutoff(fs):
    return sp.firwin(321,20000,window=('kaiser',10),fs=fs)
def low(x,fc,order=2,fs=RATE):
    return sp.sosfilt(sp.butter(order,fc,fs=fs,output='sos'),x)
def high(x,fc,order=2,fs=RATE):
    return sp.sosfilt(sp.butter(order,fc,btype='high',fs=fs,output='sos'),x)

def remap(q,v,old,new,count):
    """Project the two transverse string states onto the next speaking length.
    Position runs from the bridge to the stop. Subtract the new endpoint's linear
    equilibrium ramp when shortening. On release the extension starts at rest.
    """
    m=np.arange(1,q.shape[-1]+1)[None,:]
    n=np.arange(1,count+1)[:,None]
    span=min(old,new)
    inner=(np.sinc(span*(n/new-m/old))-np.sinc(span*(n/new+m/old)))*span/new
    position=inner
    if new<old:
        position=inner-2*(-1.)**(n+1)/(np.pi*n)*np.sin(np.pi*m*new/old)
    return q@position.T,v@inner.T

def voice(g,w,e,rng,prior=None,repick=False,params=None,*,coupled=True):
    from structure import endpoint_rates,integrated
    from voicing import VOICE
    par=VOICE if params is None else params
    acoustic=g['name'].startswith('Martin')
    if acoustic:
        finger=e.get('touch')=='finger'
        par=dict(par,pick_softness=.000184 if finger else .000064,treble_loss=4.e-8,decay=.88,finger_softness=.0007,
                 pick_noise=.065 if finger else .175)
    kind=e.get('kind','pick')
    if repick and kind in LINKED:kind='pick'
    linked=kind in LINKED
    if linked and prior is None:raise ValueError('no ringing string to continue')
    N=e['duration']*SPF
    t=np.arange(N)/RATE
    states=[stopped(g,w,e,e['frame']+min(j,e['duration']-1)) for j in range(e['duration']+1)]
    fixed=all(p['hz']==states[0]['hz'] for p in states)
    def lane(field):
        if fixed:return states[0][field]
        return np.interp(t*FPS,np.arange(len(states)),[p[field] for p in states])
    length=lane('length'); f0=lane('hz'); T=lane('newtons')
    stiff=pi**3*1.98e11*(w['core']*.001)**4/(64*T*(length*.001)**2)
    span=w['saddle'][1]-states[0]['start']
    strength=e['velocity']*(w['diameter']/.46)**.32
    delta=(.00085 if linked else .0049)*e['velocity']**2
    modes=np.arange(1,1+int(19000/np.max(f0)))
    limit=np.max(stiff)
    bound=modes*np.max(f0)*np.sqrt((1+limit*modes**2)/(1+limit))*(1+delta)*1.001
    modes=modes[bound<19000];ceiling=bound[:len(modes)]
    split=.00079 if w['core']==w['diameter'] else .00053
    polar=np.array([[1.],[1+split]])
    omega=tau*states[0]['hz']*modes*np.sqrt((1+np.min(stiff)*modes**2)/(1+np.min(stiff)))*polar
    rates=endpoint_rates(g,w,e,states,modes,coupled)
    strat=g['name']=='Strat'
    participation=.25558 if strat else 1.
    rates*=participation
    v=np.zeros_like(omega);q=np.zeros_like(v)
    if linked:
        q,v=remap(prior['q'],prior['v'],prior['span'],span,len(modes))
        hold=par['slide_hold'] if kind=='slide' else par['finger_hold']
        q*=hold;v*=hold
    carried=float(np.sum(v*v+(q*omega)**2))
    if kind in ('hammer','tap'):
        # Velocity impulse as the wire strikes the crown, distributed just inside the stop.
        point=1-min(.21,17/span)
        drive=np.sin(pi*modes*point)*np.exp(-ceiling/3200)*np.sinc(modes*12/span)
        drive*=np.exp(-np.maximum(0,ceiling-600)*par['finger_softness'])
        drive*=par['hammer']*strength/np.linalg.norm(drive)
        v+=np.array([[.85],[.15]])*drive*(1.32 if kind=='tap' else 1)
    elif kind!='slide':
        # A release excites at the departing fingertip, a pick at its bridge distance.
        release=kind=='pull'
        hit=(prior['span']+4)/span if release else (e['pick_mm']+(0 if e.get('exact_point') else rng.uniform(-2.1,2.1)))/span
        hit=np.clip(hit,.015,.989)
        drive=np.sin(pi*modes*hit)/(modes*sqrt(hit*(1-hit)))
        drive*=np.sinc(modes*(9 if release else e.get('width_mm',2.6))/span)*np.exp(-ceiling/(4300 if release else 4700+7500*e['velocity']))
        drive*=strength*(par['pull'] if release else 1)
        if release:
            drive*=np.exp(-np.maximum(0,ceiling-700)*par['release_softness'])
        if not release:
            drive*=np.exp(-np.maximum(0,ceiling-400)*(par['single_softness'] if g['name'] in ('Fireglo','Strat') else par['pick_softness']))
        if kind=='palm':drive*=np.exp(-np.maximum(0,ceiling-360)*par['palm_softness'])
        q-=drive*(np.array([[.97143],[.02857]]) if strat else np.array([[.76],[.24]]))/omega
    cutoff_weight=np.clip((19000-ceiling)/3200,0,1)
    if linked:
        # Short-wavelength motion is dissipated at the arriving or sliding finger.
        factor={'hammer':1.,'tap':.74,'pull':.4,'slide':.78}[kind]
        cutoff_weight*=np.exp(-par['contact_loss']*factor*np.maximum(0,ceiling-860))
    q*=cutoff_weight;v*=cutoff_weight
    projection=[]
    for pk in g['pickups']:
        sense=sum(np.sin(pi*modes*(w['saddle'][1]-s)/span) for s in pk['rows'])/len(pk['rows'])
        projection.append(sense*np.sinc(.5*modes*pk['aperture']/span))
    if acoustic:
        # Force at the saddle is proportional to the slope of the displacement.
        # String impedance converts transverse speed to force at each mode.
        projection=[np.full_like(ceiling,sqrt(states[0]['newtons']*w['kg_m'])**.47)]
        result=np.zeros((1,N))
    projection=np.array(projection)
    loss=(par['decay']+.00021*ceiling+par['treble_loss']*ceiling**2+(.24 if w['core']<w['diameter'] else 0))
    if g['name'] in ('Fireglo','Strat'):loss+=par['single_loss']
    if g['name']=='Strat':
        loss=.56295+.14839*(w['core']<w['diameter'])+.13112*np.minimum(modes-1,10)+.00045211*ceiling
    if kind=='palm':loss+=par['palm_loss']+par['palm_scale']*states[0]['hz']+np.minimum(300,ceiling*par['palm_slope'])
    damp=np.array([[1.23],[.76]])*loss
    result=np.zeros((1 if acoustic else 2,N))
    motion=coupled and not acoustic
    if motion:force=np.zeros((2,N))
    # Limit temporary array sizes even for long low notes. Phase is advanced across
    # the entire segment. Faster polarization stays below the guarded bandwidth.
    for j,m in enumerate(modes):
        if fixed:
            ph=omega[0,j]*(t+delta*(1-np.exp(-13*t))/13)
            end_phase=omega[0,j]*(N/RATE+delta*(1-exp(-13*N/RATE))/13)
        else:
            freq=m*f0*np.sqrt((1+stiff*m*m)/(1+stiff))*(1+delta*np.exp(-t*13))
            ph=tau/RATE*np.r_[0,np.cumsum(freq)]
            end_phase=ph[-1];ph=ph[:-1]
        # The two polarizations see different projections of the same mechanical load.
        integral,end_integral=integrated(rates[j],t)
        speed=0
        for pol in (0,1):
            weight=(1.,.18)[pol]
            angle=ph*polar[pol,0]-weight*integral.imag
            a=end_phase*polar[pol,0]-weight*end_integral.imag
            amp=v[pol,j];disp=q[pol,j]*omega[pol,j]
            signal=(disp*np.cos(angle)+amp*np.sin(angle)) if acoustic else (amp*np.cos(angle)-disp*np.sin(angle))
            envelope=np.exp(-damp[pol,j]*t-weight*integral.real)
            speed+=signal*envelope
            if motion and pol==0 and ceiling[j]<3500:
                reaction=(disp*np.cos(angle)+amp*np.sin(angle))*envelope
                force[0]+=reaction
                force[1]+=reaction if m%2 else -reaction
            decay=exp(-damp[pol,j]*N/RATE-weight*end_integral.real)
            q[pol,j]=decay*(disp*cos(a)+amp*sin(a))/omega[pol,j]
            v[pol,j]=decay*(amp*cos(a)-disp*sin(a))
        result+=projection[:,j,None]*speed
    pickup_ratio=0.
    if motion:
        from structure import pickup_response
        force*=participation*np.sqrt(T*w['kg_m'])
        relative=np.zeros_like(result)
        for i,pk in enumerate(g['pickups']):
            h=pickup_response(g['name'],e['fret'],w['saddle'][0],states[0]['start'],w['saddle'][1],pk['s'])
            relative[i]=sum(sp.oaconvolve(x,impulse)[:N] for x,impulse in zip(force,h))
        pickup_ratio=float(np.sqrt(np.sum(relative**2)/max(1e-12,np.sum(result**2))))
        result+=relative
    if not linked:
        picknoise=high(low(rng.standard_normal(N),8200),1450)
        result+=strength*par['pick_noise']*picknoise*np.exp(-t*175)
        result*=1-np.exp(-t*par['attack_rate'])
    else:
        # A contact pulse without adding another pick attack. Let the old signal
        # decay through a short overlap as the termination settles.
        size=min(N,round(RATE*.002))
        old=prior['tail'][:,:size]
        fade=.5-.5*np.cos(np.linspace(0,pi,size))
        result[:,:size]=old*(1-fade)+result[:,:size]*fade
        impact=high(low(rng.standard_normal(N),5300),1270)
        noise=.07 if kind=='slide' and w['diameter']>w['core'] else .026
        result+=noise*strength*impact*np.exp(-t*235)*(1-np.exp(-t*8500))
    u=np.arange(round(RATE*.002))/RATE
    phase=omega[:,:,None]*u
    tail=projection@np.sum(v[:,:,None]*np.cos(phase)-(q*omega)[:,:,None]*np.sin(phase),axis=0)
    if acoustic:
        tail=projection@np.sum(q[:,:,None]*omega[:,:,None]*np.cos(phase)+v[:,:,None]*np.sin(phase),axis=0)
    return result,dict(string=w['id'],kind=kind,modes=len(modes),
        pickup_motion_rms_ratio=pickup_ratio,endpoint_loss_s=rates[:12,0].real.tolist(),endpoint_shift_hz=(-rates[:12,0].imag/tau).tolist(),highest_hz=float(ceiling[-1]),
        carried=carried,frequencies_hz=[p['hz'] for p in states[:-1]],
        displacement_mm=[displacement(e,e['frame']+j) for j in range(len(states)-1)]),dict(q=q,v=v,span=span,tail=tail)

def circuit(pk):
    # Independent full-volume pickup branches. Tone shunt precedes series C3.
    s=np.poly1d([1.,0.])
    R=pk['volume_ohms']
    z=pk['resistance']+s*pk['henry']
    c=s*(pk['tone_nf']*1e-9)
    top=1+c*R
    adm=1/1.e6+pk.get('pots',2 if R==250000 else 1)/R+s*560e-12
    denom=top+z*c+z*adm*top
    if pk['series_nf']:
        bridge=s*(pk['series_nf']*1.e-9)
        denom=denom*bridge+(top+z*c)*adm
        top=top*bridge
    return sp.bilinear(top.c*pk['turns'],denom.c,fs=RATE)
def load(x,pk):
    return sp.lfilter(*circuit(pk),x)

def rig(x,ric):
    # Squeeze
    env=np.sqrt(np.maximum(0,low(x*x,11,1)))
    y=x/(1+(env/.104)**2)**(.36 if ric else .21)
    # Honey and asymmetric preamp, four times the stage sample rate
    rate=RATE*4
    u=sp.resample_poly(high(y,68),4,1,window=('kaiser',10))
    u=np.tanh((1.28 if ric else 3.19)*(u+.65*high(u,680,1,rate)))
    u=low(u,5200,1,rate)
    # Echo, taps lose high frequencies on each repeat
    tap=u
    for j in range(1,5):
        d=int(rate*(.232 if ric else .294)*j)
        tap=low(tap,3200)
        u[d:]+=.145*.37**(j-1)*tap[:-d]
    u=np.tanh(u*(1.38 if ric else 2.38)+.118)-tanh(.118)
    u=sp.fftconvolve(u,cutoff(rate),mode='same')[::4]
    # Approximate dual cone path with unequal arrival and pass band
    u=low(high(u,88),5150,4)
    u+=.24*low(np.r_[np.zeros(7),u[:-7]],3400)
    u+=.26*high(low(u,2600),1150)
    # Short studio return. Output remains mono for free stage placement.
    t=np.arange(int(.77*RATE))/RATE
    z=np.random.default_rng(30).normal(size=len(t))*np.exp(-t*9.4)
    z[:580]=0
    z=high(low(z,5700),156)
    ir=.118*z/np.linalg.norm(z)
    ir[[732,1072,1607,2151]]+=[.073,-.056,.043,.035]
    return u+sp.fftconvolve(u,ir)[:len(u)]
