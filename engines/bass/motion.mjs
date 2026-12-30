import {contacts,bodyTypes,stops} from './percussion.mjs'
// Positions are in millimetres from the nut.
export const voices=['finger','pick','slap','pop','double','ghost','hammer','pull','tap','bend','vibrato','slide','harmonic','palm',...bodyTypes,...stops]
export const labels=['Fingerstyle','Pick','Thumb slap','Pop','Double thumb','Ghost note','Hammer-on','Pull-off','Tap','Bend','Vibrato','Slide','Harmonic','Palm mute','Open-palm clap','Fingertip knock','Heel thump','Fretting-hand stop','Picking-hand stop']
export const clamp=(x,a=0,b=1)=>Math.min(b,Math.max(a,x))
export const lerp=(a,b,t)=>a+(b-a)*t
export const ease=x=>clamp(x)**2*(3-2*clamp(x))
export const at=(a,x)=>lerp(a[Math.floor(x)],a[Math.ceil(x)],x%1)
export const wireX=(w,s)=>lerp(w.nut[0],w.saddle[0],s/w.saddle[1])
export const crown=(g,x)=>Math.sqrt(g.radius*g.radius-x*x)-g.radius
export const strand=(g,w,f,s,d=0)=>{
 const S=at(g.frets,f),A=wireX(w,S)+d,t=clamp((s-S)/(w.saddle[1]-S))
 return [wireX(w,s)+d*(1-t),s,lerp(f?crown(g,A)+w.diameter/2:w.nut[2],w.saddle[2],t)]
}
export function action(g,e){
 const {string:i,style:k,fret:f}=e,w=g.strings[i],last=g.frets.length-1
 if(!Number.isInteger(i)||!w||!Number.isInteger(f)||f<0||f>last||!voices.includes(k))throw Error('Invalid bass gesture')
 const v=e.velocity??.72,duration=e.duration??1.35
 if(!(v>0&&v<=1&&duration>=.15&&duration<=20))throw Error('Invalid duration or velocity')
 const body=bodyTypes.includes(k)
 const offset=e.offset??0
 if(!Number.isFinite(offset)||Math.abs(offset)>12)throw Error('Strike outside the verified wing patch')
 const hits=contacts(g,k,v,offset)
 const stop=stops.includes(k)?e.stop??Math.min(.52,duration*.54):null
 if(stop!=null&&(!(stop>.045)||stop>=duration-.065))throw Error('Invalid stop time')
 const first=body||k==='harmonic'||k==='ghost'?0:f
 let target=e.target??(k==='hammer'?f+2:k==='pull'?f-2:k==='slide'?f+3:first)
 if(!Number.isInteger(target)||target<0||target>last||k==='hammer'&&target<=f||k==='pull'&&target>=f||k==='slide'&&target===f)throw Error('Invalid destination fret')
 if(!first&&['tap','bend','vibrato','slide'].includes(k))throw Error('Choose a fretted note')
 const L=w.saddle[1],end=g.frets[last],thumb=['slap','double'].includes(k)
 const node=k==='harmonic'?(f===5?4:f===7?3:2):0
 const pos=body?hits[0].s:k==='tap'?g.frets[f]-5:thumb?Math.max(end-6,g.frets[f]+12):k==='palm'?L-46:k==='pop'?end+55:
   e.pickS??(g.pickups[0].s+45)
 // Keep the hand off the 4001 bridge pickup cover. The mute rests at the saddles.
 if(!body&&k!=='tap'&&(pos<Math.max(g.frets[first],g.frets[target])+8||pos>L-15||g.name==='4001'&&Math.abs(pos-738)<27))throw Error('Contact outside available picking area')
 if(k==='rhStop'&&g.name==='4001'&&pos<=765&&pos+45>=711)throw Error('Stop pads intersect bridge cover')
 const change=e.change??Math.min(.32,duration*.43),up=e.up??Math.min(.16,duration*.4)
 const lf=e.left??(k==='pull'?4:k==='bend'||k==='vibrato'?3:1)
 const rf=k==='tap'?'tap':k==='pick'?'pick':thumb?'thumb':e.right??'index'
 if(!Number.isInteger(lf)||lf<1||lf>4||!['tap','pick','thumb','index','middle'].includes(rf))throw Error('Unknown finger')
 if((k==='hammer'||k==='pull')&&Math.abs(g.frets[target]-g.frets[f])>89)throw Error('Shift the hand before this legato stretch')
 const sign=i>1?-1:1
 const bends=w.notes[first].bends
 let mm=0
 if(['bend','vibrato'].includes(k)){
  const requested=e.cents??(k==='bend'?80:20)
  let lo=0,hi=Math.min(10,bends.length-1)
  for(let j=0;j<24;j++){
   const mid=(lo+hi)/2
   if(1200*Math.log2(at(bends,mid))>requested)hi=mid;else lo=mid
  }
  mm=hi*sign
 }
 return {style:k,body,hits,stop,string:i,handFret:body?5:f,fret:first,target,velocity:v,duration,change,up,lf,rf,pos,mm,node,
   mute:e.mute??Math.max(.08,duration-.095),direction:body?'onto the body':k==='double'?'through / return':thumb?'toward frets':k==='pop'?'away from body':k==='tap'?'onto fret':k==='pick'?'downstroke':'rest stroke',
   contact:body?k:thumb?'thumb edge':k==='pop'?'hooked pad':k==='pick'?'plectrum':k==='tap'?'fingertip':'pad'}
}
export function state(a,t){
 const k=a.style
 let f=a.fret,x=0,l=a.lf
 if(k==='slide')f=lerp(a.fret,a.target,ease((t-a.change*.55)/(a.change*1.15)))
 if((k==='hammer'||k==='pull')&&t>=a.change){f=a.target;l=k==='hammer'?4:1}
 if(k==='bend')x=a.mm*ease((t-.065)/.26)*(1-ease((t-a.mute*.64)/.2))
 if(k==='vibrato')x=a.mm*(.5-.5*Math.cos(2*Math.PI*5.4*Math.max(0,t-.06)))
 return [f,l,x]
}
export function press(g,a,f){
 const y=at(g.frets,f)
 return y-Math.min(5.5,.36*(y-at(g.frets,Math.max(0,f-1))))
}
