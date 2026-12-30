"""Nonlinear hammer contact and frequency-domain geometry shared with the modal continuation."""
import ctypes as C, subprocess, tempfile
from pathlib import Path

import numpy as np
from math import pi
here=Path(__file__).resolve().parent
tmp=tempfile.TemporaryDirectory()
so=Path(tmp.name)/'hammer.so'
subprocess.run(['cc','-std=c11','-O3','-ffast-math','-fPIC','-shared',str(here/'strike.c'),'-o',str(so),'-lm'],check=True)
lib=C.CDLL(str(so))
da=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.hit.argtypes=[C.c_int]*3+[C.c_double]*8+[da]*5
lib.ring.argtypes=[C.c_int]*2+[da]*5
lib.hit.restype=lib.ring.restype=None
notes=np.arange(24,109,12)
def speed(v):return .19+4.32*(v/127)**1.65
def parameters(n):
    return np.interp(n,notes,[1.95,2.12,2.24,2.4,2.55,2.68,2.83,2.95]),.085
def strike(k,velocity,soft=0.,stiffness=None,fs=192000,velocity_ms=None):
    wires=k['wires'];w=wires[0];L=w['L'];n=k['midi']
    exponent,loss=parameters(n)
    if stiffness is None:stiffness=k['stiffness']
    speed0=(speed(velocity) if velocity_ms is None else velocity_ms)*(1-.18*soft)
    m=np.arange(1,1+min(420,int(22500/k['Hz'])))
    tension=np.array([x['T'] for x in wires])[:,None]
    wave=m*pi/L
    omega=np.sqrt((tension+w['EI']*wave**2)/w['mu'])*wave
    m=m[omega.max(axis=0)<2*pi*22000]
    omega=np.ascontiguousarray(omega[:,:len(m)])
    # A distributed rectangular patch centred at the actual strike location.
    width=np.interp(n,[21,60,108],[.006,.0037,.0018])
    window=np.tile(np.sin(pi*m*k['ratio'])*np.sinc(width*m/(2*L)),(len(wires),1))
    slope=-tension*(m*pi/L)*(-1.)**m
    mm=w['mu']*L/2
    steps=round(fs*.010)
    trace=np.zeros((steps,10))
    state=np.zeros((2,*omega.shape))
    lib.hit(steps,len(wires),len(m),1/fs,speed0,k['hammer_kg'],mm,exponent,stiffness,loss,soft,omega,window,slope,trace,state)
    force=trace[:,9];idx=np.flatnonzero(force>.001)
    assert len(idx) and np.isfinite(trace).all() and idx[-1]<steps-2,(n,velocity,stiffness)
    impulse=force.sum()/fs;v=trace[-1,7]
    energy=.5*mm*((omega*state[0])**2+state[1]**2).sum()
    diag=dict(peak_N=float(force.max()),contact_ms=float((idx[-1]+1)*1000/fs),
              loaded_ms=float(len(idx)*1000/fs),peak_ms=float(np.argmax(force)*1000/fs),
              impulse_Ns=float(impulse),velocity_m_s=float(speed0),rebound_m_s=float(v),
              mass_kg=k['hammer_kg'],compression_mm=float(trace[:,3:6].max()*1000),
              incident_J=float(.5*k['hammer_kg']*speed0**2),strings_J=float(energy),
              return_J=float(.5*k['hammer_kg']*v**2),
              peaks_N=trace[:,:len(wires)].max(axis=0).tolist(),
              impulses_Ns=(trace[:,:len(wires)].sum(axis=0)/fs).tolist())
    return omega,slope,state,trace,diag
