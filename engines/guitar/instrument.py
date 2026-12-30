"""Millimetres. Nut = 0. x toward treble, s toward tail, z toward listener."""
from math import *
L=628.65
ACOUSTICS=('Martin','MartinD','MartinM','MartinMD')
def crown(g,x):
    r=g['radius']
    return sqrt(r*r-x*x)-r

def width(g,s):
    return g['nut_width']+(g['width12']-g['nut_width'])*s*2/g['scale']

def describe(model):
    if model in ACOUSTICS:return dreadnought(model)
    ric=model=='Fireglo'
    g=dict(name=model,scale=L,nut_width=41.4 if ric else 42.85,width12=49.05 if ric else 52.2,
           radius=184.15 if ric else 304.8,frets=[L*(1-2**(-n/12)) for n in range(22 if ric else 23)],
           pickups=[dict(s=s,rows=[s] if ric else [s-9,s+9],aperture=10 if ric else 7,
                         resistance=(3700 if s<500 else 7000) if ric else (7890 if s<500 else 7870),
                         henry=1.808*((3700 if s<500 else 7000)/7320)**2 if ric else 4.1,
                         series_nf=4.7 if ric and s>500 else 0,volume_ohms=250000 if ric else 500000,
                         tone_nf=47 if ric else 22,turns=(3700 if s<500 else 7000)/7320 if ric else 1)
                    for s in ([468,591] if ric else [482,586])],strings=[])
    for i,midi in enumerate([40,45,50,55,59,64]):
        for j in range(1+int(ric)):
            mil=([26,20,13,10,13,10] if j else [46,36,26,20,13,10] if ric else [46,36,26,17,13,10])[i]
            d=.0254*mil
            core=d if mil<20 else d*.29+.115
            f=440*2**((midi-69+(12 if j and i<4 else 0)+(.018 if j else 0))/12)
            x=(i-2.5)*(6.55 if ric else 7.15)+(j-.5)*2.15*ric
            b=(i-2.5)*(9.65 if ric else 10.4)+(j-.5)*2.55*ric
            s=L+([2.9,2.3,1.7,1.3,1.55,.85] if ric else [3.6,2.9,1.9,3,1.9,1.1])[i]
            nut=[x,0,crown(g,x)+.30+d/2]
            saddle=[b,s,crown(g,b)+3.65-.19*i+d/2]
            mu=7850*pi*(d*.0005)**2*(1 if d==core else .81)
            tension=mu*(2*f*dist(nut,saddle)*.001)**2
            g['strings'].append(dict(id=f'{model}.{6-i}.'+('mate' if j else 'main'),course=6-i,
                nut=nut,saddle=saddle,hz=f,diameter=d,core=core,kg_m=mu,newtons=tension))
    return g

def pose(g,w,fret,mm,held=0):
    if not 0<=fret<len(g['frets']) or (not fret and mm): raise ValueError('invalid stop')
    a,b=w['nut'],w['saddle']
    def at(s):return [u+(v-u)*s/b[1] for u,v in zip(a,b)]
    if not fret:
        path=[a,at(1),at(2),at(3),at(4),at(5),at(8),at(12),b]
        return dict(path=path,hz=w['hz'],newtons=w['newtons'],length=dist(a,b),start=0)
    s=g['frets'][fret]
    x=at(s)[0]+mm
    if abs(x)+w['diameter']/2>=width(g,s)/2: raise ValueError('off fret')
    p=s-min(5,(s-g['frets'][fret-1])*.42)
    finger=[at(p)[0]+mm,p,crown(g,at(p)[0]+mm)+w['diameter']/2-.18]
    stop=[x,s,crown(g,x)+w['diameter']/2]
    # Behind the fingertip the preceding crown also supports the wire.
    q=g['frets'][fret-1] if fret>1 else p/2
    back=[u+(v-u)*q/p for u,v in zip(a,finger)]
    if fret>1:back[2]=max(back[2],crown(g,back[0])+w['diameter']/2)
    if held:
        if not 0<held<fret:raise ValueError('lower contact must precede the sounding fret')
        first=pose(g,w,held,0)['path']
        # Keep the lower fingertip down. The preceding crown is shared for a semitone.
        lower=[a,first[-4],first[-3],first[-2]]
        low=lower[-1]
        if held==fret-1:
            back=[(u+v)/2 for u,v in zip(low,finger)]
        else:
            back=[u+(v-u)*(q-low[1])/(p-low[1]) for u,v in zip(low,finger)]
            back[2]=max(back[2],crown(g,back[0])+w['diameter']/2)
        # A shallow arc clears intervening crowns on the radiused board.
        mid=[(u+v)/2 for u,v in zip(low,back)]
        for y in g['frets'][held+1:fret-1]:
            t=(y-low[1])/(back[1]-low[1])
            x,_,z=[u+(v-u)*t for u,v in zip(low,back)]
            rise=(crown(g,x)+w['diameter']/2-z)/(2*min(t,1-t))
            mid[2]=max(mid[2],.5*(low[2]+back[2])+rise)
        path=lower+[mid,back,finger,stop,b]
    else:
        # Split the lead-in without changing its shape. All wires share one topology.
        path=[a]+[[u+(v-u)*i/5 for u,v in zip(a,back)] for i in (1,2,3,4)]+[back,finger,stop,b]
    length=dist(stop,b)
    extension=sum(dist(u,v) for u,v in zip(path,path[1:]))-dist(a,b)
    tension=w['newtons']+1.98e11*pi*(w['core']*.0005)**2*extension/(dist(a,b)+75)
    return dict(path=path,hz=500*sqrt(tension/w['kg_m'])/length,newtons=tension,length=length,start=s)

def dreadnought(model):
    scale=645.16
    medium=model in ('MartinM','MartinMD')
    drop=model.endswith('D')
    g=dict(name=model,scale=scale,nut_width=44.45,width12=53.975,radius=406.4,
           frets=[scale*(1-2**(-n/12)) for n in range(21)],pickups=[],strings=[],
           tuning='DADGBE' if drop else 'EADGBE',soundhole=[0,510,50.8],
           brace=[[[-125,462],[154,750]],[[125,462],[-154,750]],
                  [[-134,420],[134,420]],[[-94,702],[147,786]],[[-130,755],[87,824]]])
    gauges=[56,45,35,26,17,13] if medium else [52,42,32,23,15,11]
    for i,(midi,mil) in enumerate(zip([40,45,50,55,59,64],gauges)):
        x=(i-2.5)*7.53
        b=(i-2.5)*10.95375
        d=.0254*mil;core=d if mil<20 else .255*d+.12
        f=440*2**((midi-69)/12)
        nut=[x,0,crown(g,x)+.36+d/2]
        saddle=[b,scale+[3.75,3.05,2.3,1.65,2.5,1.45][i],crown(g,b)+4.62-.21*i+d/2]
        mu=7850*pi*(d*.0005)**2*(1 if d==core else .858)
        tension=mu*(2*f*dist(nut,saddle)*.001)**2
        g['strings'].append(dict(id=f'Martin.{6-i}.main',course=6-i,nut=nut,saddle=saddle,
                                  hz=f,diameter=d,core=core,kg_m=mu,newtons=tension))
    factor=(190.9 if medium else 155.1)*4.448221615/sum(w['newtons'] for w in g['strings'])
    for w in g['strings']:
        w['kg_m']*=factor;w['newtons']*=factor
    if model=='MartinD':
        # Custom heavy bass. Use the medium set A and D. Estimate .054 mass from
        # the published D'Addario PB054/PB052 tension ratio at the same pitch.
        g['strings'][1:3]=dreadnought('MartinM')['strings'][1:3]
        w=g['strings'][0]
        w['kg_m']*=26.8/25.2;w['newtons']*=26.8/25.2
        w['diameter']=.054*25.4;w['core']=.255*w['diameter']+.12
        for key in ('nut','saddle'):w[key][2]+=.001*25.4
    if drop:
        w=g['strings'][0];w['hz']*=2**(-2/12);w['newtons']*=2**(-4/12)
    return g
