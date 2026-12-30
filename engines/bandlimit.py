"""Fractional event timing and compact post-corrections. All kernels generated locally."""
from functools import lru_cache
import numpy as np
from scipy.signal import fftconvolve, firwin, resample_poly
from scipy.integrate import cumulative_trapezoid

@lru_cache
def residuals():
    # Difference between a windowed ideal lowpass response and a naive step/ramp.
    x=np.linspace(-24.,24.,48*2048+1)
    h=.89*np.sinc(.89*x)*np.kaiser(len(x),9.5)
    step=cumulative_trapezoid(h,x,initial=0);step/=step[-1]
    ramp=cumulative_trapezoid(step,x,initial=0)
    return x,step,ramp
def correct(y,when,jump=0.,slope=0.):
    """Apply value and slope residuals at a sub-sample boundary in sample coordinates."""
    x,step,ramp=residuals()
    start=max(0,int(np.ceil(when-24)));stop=min(len(y),int(when+24)+1)
    if start>=stop:return
    d=np.arange(start,stop)-when
    if jump:y[start:stop]+=jump*(np.interp(d,x,step)-(d>=0))
    if slope:y[start:stop]+=slope*(np.interp(d,x,ramp)-d.clip(0))
@lru_cache(maxsize=129)
def lowpass(tick):
    # Kaiser fractional-delay decimator. Passband through 19 kHz, stop by Nyquist.
    x=np.arange(-128,129)/4-tick/128
    h=.882*np.sinc(.882*x)*np.kaiser(len(x),10.8)
    return h/h.sum()
def attack(load,frac):
    # A fractional event offset, interpolated between phases. Preserve both filter wings.
    i=int(frac*128)
    h=lowpass(i)+(frac*128-i)*(lowpass(min(128,i+1))-lowpass(i))
    return fftconvolve(load,h)[::4]
def softclip(x,up=4):
    # The smooth nonlinear master has no discrete corner. Oversample that stage separately.
    out=np.empty_like(x)
    for k in range(x.shape[1]):
        upsampled=resample_poly(x[:,k],up,1,window=('kaiser',10.))
        np.tanh(upsampled,out=upsampled)
        out[:,k]=resample_poly(upsampled,1,up,window=('kaiser',10.))
    return out
