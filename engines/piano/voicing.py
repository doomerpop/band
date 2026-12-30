"""Passive bridge coupling of each unison's free transverse modes."""
import numpy as np
from functools import lru_cache
from scipy.signal import lfilter
from pathlib import Path
import json
trim=json.loads(Path(__file__).with_name('regulation.json').read_text())

even=json.loads(Path(__file__).with_name('even.json').read_text())
def unison_system(freq,n):
    # A rank-one load acts on the shared velocity coordinate at each partial.
    # Separate intrinsic wire loss remains when the wires radiate out of phase.
    count=freq.shape[0]
    f=freq.mean(axis=0)
    a=np.zeros((len(f),count,count),complex)
    idx=np.arange(count)
    a[:,idx,idx]=2j*np.pi*freq.T
    metal=.23+.00024*f+1.5e-8*f*f+np.interp(f,[30,235,370,585,900,1500,2050,2850,4000,8000],[0,0,.03,.43,.54,.91,1.17,.61,1.28,1.7])
    # More rapid loss of bending-dominated upper partials near the top of the scale.
    metal+=np.clip((n-95)/7,0,1)*np.maximum(f-4000,0)**2*3.8e-7
    a[:,idx,idx]-=metal[:,None]
    bridge=np.interp(np.log2(f),np.log2([25,120,260,500,1050,2000,4200,8500,22000]),
                     [.34,.40,.60,.78,1.15,1.97,4.15,9.9,31.])
    # A positive real component dissipates energy. Reactive phase shifts
    # split the common and differential modes to reduce regular beat nulls.
    reactive=np.minimum(bridge*1.45,.00195*f) if count>1 else 0.
    a-=(bridge+1j*reactive)[:,None,None]/count
    # Orthogonal polarization, lightly loaded. Reciprocal imaginary off-diagonals
    # exchange energy but add no gain to the Hermitian part of the generator.
    horizontal=np.zeros_like(a)
    horizontal[:,idx,idx]=2j*np.pi*freq.T-.86*metal[:,None]
    horizontal-=.31*bridge[:,None,None]/count
    split=np.minimum(.00054*f,.53)*(.99+.06*np.cos(n*1.7))*np.interp(n,[72,86,98],[1,.5,.20])
    coupling=1j*split[:,None,None]*np.eye(count)[None,:,:]
    full=np.concatenate((np.concatenate((a,coupling),axis=2),
                         np.concatenate((coupling,horizontal),axis=2)),axis=1)
    # Compensate the longer tail at the break by loading the bridge more.
    adjustment=np.interp(n,[21,30,34,37,39,44,46,55,60,66,72,76,82,86,93,99,108],
                       [-.03,.0,-.12,-.14,.35,.40,0,0,.03,-.09,.03,-.09,-.18,-.12,-.05,0,.0])+even[n-21][1]
    # Preserve independent loss on both axes, including in quiet differential modes.
    full-=np.maximum(adjustment,-.53*metal)[:,None,None]*np.eye(2*count)[None,:,:]
    return full

@lru_cache(maxsize=88)
def poles(note,shape,frequency):
    freq=np.frombuffer(frequency,dtype=np.float64).reshape(shape)
    system=unison_system(freq,note)
    values,vectors=np.linalg.eig(system)
    inv=np.linalg.inv(vectors)
    assert np.all(values.real<0)
    return values,vectors,inv

def ensemble(note,freq,initial):
    rates,vec,inv=poles(note,freq.shape,freq.tobytes())
    amp=np.einsum('ijk,ik->ij',inv[:,:,:freq.shape[0]],initial.T)
    return rates,vec[:,:freq.shape[0]].sum(axis=1)*amp

def radiation(k,velocity,load):
    # A bounded pressure/velocity lead in the low register. Stronger
    # driving excites more short-wavelength motion. Coefficients are voiced.
    n=k['midi']
    depth=np.interp(n,[21,31,45,53,62,69],[.70,1.08,.90,.77,.025,0.])
    load*=10**(trim[str(n)]/20)
    # Smooth velocity-dependent shelving. Anchor the gain at the fundamental.
    # Apply to the complete transient and tail to avoid a step at the handoff.
    db=np.interp(velocity,[.4,.83,1.94,3.86,4.51],[-14,-12,-6.2,1,2.0])
    db*=np.interp(n,[21,38,51,62,75,89,108],[-.18,-.27,.11,1,.92,.56,.28])
    shelf,_,gain_trim=even[n-21]
    db+=shelf
    load*=10**(gain_trim/20)
    corner=max(340,1.43*k['Hz'])
    q=np.tan(np.pi*corner/48000)
    hf=10**(db/40)
    b=np.array([q+hf,q-hf]);a=np.array([q+1/hf,q-1/hf])
    z=np.exp(-2j*np.pi*k['Hz']/48000)
    gain=abs((b[0]+b[1]*z)/(a[0]+a[1]*z))
    dynamics=np.interp(n,[21,50,65,80,92,108],[.24,.16,.30,.36,.18,0])
    focus=np.interp(n,[21,28,36,42,49,58,64,71,79,88,95,102,108],
                       [-4,-2.,-1.6,-1.4,-.7,1.95,1.95,-3.3,-2.5,2.,-.6,-1.,-1.7])
    load=lfilter(b,a,load)*10**(focus/20)*np.clip(velocity/1.94,.27,2.4)**dynamics/gain
    if not depth:return load
    corner=np.interp(velocity,[.5,2.2,4.5],[135,310,650])
    pole=np.exp(-2*np.pi*corner/48000)
    wet=lfilter([.5*(1+pole),-.5*(1+pole)],[1,-pole],load)
    scale=np.interp(velocity,[.5,2.2,4.5],[1.20,1.85,3.05])
    # A partial lead for low notes after the percussive edge subsides.
    persistence=np.interp(n,[21,32,40,48,56],[.22,.36,.32,.22,0])
    t=np.arange(len(wet))/48000
    wet*=1+persistence*(1-np.exp(-np.maximum(0,t-.03)*16))**2
    return (1-.92*depth)*load+depth*scale*wet
