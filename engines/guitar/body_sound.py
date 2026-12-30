import numpy as np
from scipy import signal as sp
from gestures import *
from sound import voice,low,high,cutoff
from structure import acoustic,radiation

def soundboard(spec):
    assert spec['name'].startswith('Martin')
    a=acoustic()
    return radiation(a),dict(litres=a['litres'],port_hz=a['port'],coupled_hz=a['freq'][:3].tolist(),
        coupled_modes=a['freq'].tolist(),quality=a['q'].tolist(),bare_top_hz=a['top'].tolist(),
        bare_back_hz=a['rear'].tolist(),nodes=len(a['grid'])+len(a['rear_grid']),
        top_mass_kg=a['mt'],back_mass_kg=a['mb'])

def sympathetic(g,feed,events):
    """One scattering pass. Only wire j != i may receive energy from bridge force i.
    Reset the receiver's exposed span when fretting or damping prevents open ringing.
    """
    from structure import endpoint_rates,decay_ir
    from scipy.ndimage import uniform_filter1d
    a=acoustic()
    B=a['bridge']
    t=np.arange(round(.32*RATE))/RATE
    kernels=np.array([decay_ir(f,q,t) for f,q in zip(a['freq'],a['q'])])
    bank=(B[:,None,:]*B[None,:,:])@kernels/RATE
    out=np.zeros_like(feed)
    for j,w in enumerate(g['strings']):
        vel=sum(sp.oaconvolve(row,bank[i,j])[:len(row)] for i,row in enumerate(feed) if i!=j)
        p=pose(g,w,0,0);T=p['newtons'];L=p['length']*.001
        n=np.arange(1,1+int(3200/w['hz']))
        load=endpoint_rates(g,w,dict(fret=0),[p],n)[:,0]
        k=pi**3*1.98e11*(w['core']*.001)**4/(64*T*L**2)
        freq=n*w['hz']*np.sqrt((1+k*n*n)/(1+k))-load.imag/tau
        # Force reaction to a velocity at one endpoint, a damped modal
        # expansion of the string impedance. Same normal projection as self-load.
        tt=np.arange(min(len(vel),2*RATE))/RATE
        reaction=np.zeros_like(tt)
        for f,z in zip(freq,load):
            loss=1.35+.00028*f+4e-8*f*f+z.real
            reaction+=decay_ir(f,pi*f/loss,tt)*np.exp(-f/2350)
        reaction*=-.105*2*T/(L*RATE)
        reaction[-1200:]*=np.linspace(1,0,1200)
        free=np.ones(len(vel),bool)
        for e in events:
            if e['course']==w['course'] and (e['fret'] or e.get('kind')=='palm' or e.get('mute')):
                free[max(0,(e['frame']-3)*SPF):(e['frame']+e['duration']+3)*SPF]=False
        cuts=np.flatnonzero(np.diff(np.r_[False,free,False])).reshape(-1,2)
        for lo,hi in cuts:
            out[j,lo:hi]=sp.fftconvolve(vel[lo:hi],reaction)[:hi-lo]
        out[j]*=uniform_filter1d(free.astype(float),960,mode='nearest')
    return out

def paths(feed,impulses):
    force=feed.sum(axis=0)
    def sense(ir):
        vel=sum(sp.fftconvolve(x,h)[:len(x)] for x,h in zip(feed,ir))
        # Far-field pressure follows volume acceleration. Roll off the
        # differentiator above the low modes where finite aperture matters.
        return high(vel,630,1)
    direct=high(force,68)
    outside,underside=map(sense,impulses)
    top=low(high(1850*outside,48),7200)+.42*direct+.62*high(force,540,1)
    top+=.52*high(force,2250,1)
    air=top.copy()
    for t,k in [(.0082,.107),(.0137,-.068),(.0218,.058),(.045,.03)]:
        n=int(t*RATE);air[n:]+=k*low(top[:-n],5600)
    # Sparse reflections and a diffuse tail are specific to the outside mic.
    t=np.arange(24000)/RATE
    room=high(low(np.random.default_rng(45).standard_normal(len(t)),6400),125)*np.exp(-t*11)
    room[:840]=0
    air+=sp.fftconvolve(top,room*.127/np.linalg.norm(room))[:len(top)]
    element=low(direct+.5*high(direct,1850),9800)
    mic=low(1280*underside,8400)+.63*direct+.31*high(direct,1900)
    # Complementary LF support and an adjustable wideband element contribution.
    electric=mic+low(element-mic,250,1)+.17*high(element-mic,250,1)
    return [sp.fftconvolve(y,cutoff(RATE),mode='same') for y in (air,electric)]
