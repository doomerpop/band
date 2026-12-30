"""Offline, no samples. Transverse stiff-string modes driven by a common felt mass."""
import numpy as np
from scipy.signal import fftconvolve,butter,sosfilt,lfilter
import math
rate=48000
from impact import strike,lib
from voicing import ensemble,radiation
from bandlimit import attack,correct


def solve(k,velocity,soft=0):
    omega,slope,state,trace,diag=strike(k,velocity,soft)
    freq=omega/(2*np.pi)
    # Fundamental decay envelopes.
    decay=.54+.00138*freq+.000000053*freq**2
    # q(t)=Im(A exp(i omega (t-0.010))) after the contact solve.
    ph=state[1]/omega+1j*state[0]
    diag['transverse']=[(float(f[0]),float(abs(u[0])*1000),float(np.angle(u[0]*np.exp(-.01j*w[0]))),float(d[0]))
         for f,u,d,w in zip(freq,ph,decay,omega)]
    return freq,ph*slope,decay,diag,trace

def excite(k,velocity,soft=0):
    return solve(k,velocity,soft)[:4]

def radiate(k,event,length,frac):
    freq,load,decay,d,trace=solve(k,event['v'],event['soft'])
    # Spectral taper of the free tail matches the decimated attack. A short
    # overlap discards the trailing edge of the decimator's FIR response.
    omega=freq*2*np.pi
    hz=np.clip((freq-19000)/4000,0,1)
    gains=np.cos(hz*np.pi/2)**2
    anchor=round(rate*.010)
    begin=anchor-84
    first=load*gains*np.exp(1j*omega*(begin-anchor-frac)/rate)
    out=np.zeros(length+32)
    prefix=attack(trace[:,8],frac)
    out[:len(prefix)]=prefix
    app=np.zeros(length-begin)
    rates,amplitudes=ensemble(k['midi'],freq,first)
    pole=np.exp(rates/rate)
    lib.ring(len(app),pole.size,2*pole.real,abs(pole)**2,amplitudes.imag.copy(),(amplitudes*pole).imag.copy(),app)
    fade=np.sin(np.linspace(0,np.pi/2,48))**2
    off=begin+32
    out[off:off+48]+=fade*(app[:48]-out[off:off+48])
    out[off+48:]=app[48:]
    if k['damped']:
        when=(event.get('ring_end',event['end'])-event['time'])*rate+32+frac
        damper=(25+min(50,k['Hz']*.08))/rate
        slope=-damper*np.interp(when,np.arange(len(out)),out)
        out*=np.exp(-np.maximum(0,np.arange(len(out))-when)*damper)
        correct(out,when,slope=slope)
    size=min(2400,len(out))
    out[-size:]*=np.cos(np.linspace(0,np.pi/2,size))**2
    return radiation(k,d['velocity_m_s'],out),d,trace

def plate_modes():
    m,n=np.mgrid[1:27,1:42]
    ax=np.pi*m/1.44;ay=np.pi*n/2.18
    flex=(330*ax**4+2*420*(ax*ay)**2+1280*ay**4)/(4.4*(2*np.pi)**2)
    A=76**2-flex[0,0]
    B=(106**2-flex[0,1]-A)/3
    C=(149**2-flex[1,0]-A)/3
    return ax,ay,2*np.pi*np.sqrt(flex+A+B*(n*n-1)+C*(m*m-1))
def board(source,receiver):
    # Reduced orthotropic rectangular plate, effective rib stiffening and rim restraint.
    x,y=source[:2];u,v=receiver[:2]
    ax,ay,omega=plate_modes()
    def phi(x,y):return np.sin(ax*(x+.72))*np.sin(ay*(y-.53))
    wt=phi(x,y)*phi(u,v)/(4.4*1.44*2.18/4)
    h=np.zeros(16384)
    for w,a in zip(omega.flat,wt.flat):
        if w>2*np.pi*18000:continue
        p=np.exp((1j*w-11-.012*w)/rate)
        h+=lfilter([1],[1,-2*p.real,abs(p)**2],np.zeros(len(h)),zi=[a,-a*p.real])[0]
    return h/rate
