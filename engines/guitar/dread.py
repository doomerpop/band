"""Shared dreadnought outline and tapered cavity, mm. Nut at 0."""
import numpy as np
from scipy.interpolate import CubicSpline
shoulder=[(0,357.8),(59,359),(102,366),(131,380),(147,403),(154,439),(151,483),(146,535),(151,573),(169,620),(190,675),(197.5,722),(194,764),(181,798),(155,825),(114,848),(56,862),(0,865.7)]
def edge():
    p=np.array(shoulder+[(-x,y) for x,y in shoulder[-2::-1]])
    t=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    return CubicSpline(t,p,bc_type='periodic')(np.linspace(0,t[-1],960,endpoint=False))
def depth(y):return 98+25.5*(y-358)/508
