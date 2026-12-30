"""Frame-based gestures on a fretted string."""
from instrument import *
FPS=60
RATE=48000
SPF=RATE//FPS
LINKED={'hammer','pull','tap','slide'}
def displacement(e,frame):
    t=frame-e['frame']
    pts=e['bend']
    for (a,u),(b,v) in zip(pts,pts[1:]):
        if t<=b:return u+(v-u)*max(0,(t-a)/(b-a))
    return pts[-1][1]
def stopped(g,w,e,frame):
    return pose(g,w,e['fret'],displacement(e,frame),e.get('held',0))
