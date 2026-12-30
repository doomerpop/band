import {percussion} from './percussion.mjs'
import {action,voices,state,at,lerp,clamp,ease} from './motion.mjs'
import {rig,presets} from './rig.mjs'
export {voices,rig,presets}
const pi=Math.PI, tau=2*pi, sr=96000
const sinc=x=>Math.abs(x)<1e-9?1:Math.sin(x)/x
const vector=n=>new Float64Array(n)
const fir=Array.from({length:65},(_,i)=>.445*sinc(.445*pi*(i-32))*(.42-.5*Math.cos(tau*i/64)+.08*Math.cos(2*tau*i/64)))
function down(x,count){
 let y=vector(count)
 for(let j=0;j<count;j++)for(let h=0;h<65;h++)y[j]+=fir[h]*(x[2*j+h-32]||0)
 return y
}
// Project onto the new length with a common fixed bridge. The instantaneous
// support subtracts a ramp in displacement while velocity is restricted.
function transfer(q,v,old,next){
 const N=q.length,qn=vector(N),vn=vector(N),u=Math.min(old,next)
 for(let j=1;j<=N;j++){
  for(let m=1;m<=N;m++){
   const b=(sinc(pi*u*(j/next-m/old))-sinc(pi*u*(j/next+m/old)))*u/next
   const h=next<old?2*(-1)**(j+1)*Math.sin(pi*m*next/old)/(pi*j):0
   qn[j-1]+=(b-h)*q[m-1];vn[j-1]+=b*v[m-1]
  }
 }
 q.set(qn);v.set(vn)
}
function contacts(note,N){
 // Concentrate constraints at the first few higher frets and near the striking hand.
 const rows=[]
 for(let j=0;j<note.stops.length;j++){
  if(j>=4&&j<note.stops.length-4&&j%3)continue
  const [t,gap]=note.stops[j],w=vector(N)
  let norm=0
  for(let k=0;k<N;k++){w[k]=Math.sin((k+1)*pi*(1-t));norm+=w[k]*w[k]}
  rows.push({w,gap,norm})
 }
 return rows
}
export function gesture(g,e,prior){
 const a=action(g,{...e,duration:Math.min(20,e.duration)}),k=a.style,w=g.strings[a.string],L=w.saddle[1],notes=w.notes
 a.duration=e.duration
 a.mute=Infinity
 const count=e.length,N=Math.min(100,notes[a.fret].hz.length,notes[a.target].hz.length)
 const acoustic=percussion(g,a,count)
 if(a.body)return {a,...acoustic,impacts:0,peakOverlap:0,transferred:0,frames:[],traces:[]}
 const q=vector(N),v=vector(N),c=vector(N),s=vector(N),u=vector(N),gain=vector(N),tap0=vector(N),tap1=vector(N)
 let note=notes[a.fret],rows=contacts(note,N),freq=note.hz[0],current=a.fret
 const raw=[vector(count*2),vector(count*2)],frames=[],traces=[]
 const leg=k==='hammer'||k==='pull',slap=k==='slap'||k==='double',pop=k==='pop'
 let impacts=0,transferred=0,peakOverlap=0,attack=0,prev=0,prev2=0,mm=0,trigger=0
 const force=a.velocity
 function excite(type){
  const impulse=type==='slap'||type==='tap'||type==='hammer'
  const contact=type==='hammer'||type==='tap'?note.length-10:type==='pull'?L-g.frets[a.fret]:L-a.pos
  const z=clamp(contact/note.length,.01,.99)
  const width=({finger:10,pick:1.4,slap:15,pop:5,up:4,ghost:12,tap:6,hammer:7,palm:10,pull:6})[type]??8
  const d=({pick:-1.7,pop:5.6,up:3.3,ghost:-1.25,pull:1.25,palm:-1.7})[type]??-1.8
  for(let j=0;j<N;j++){
   const n=(j+1)*pi
   const shape=Math.sin(n*z)*sinc(n*width/(2*note.length))
   if(impulse)v[j]-=force*shape*(type==='slap'?1050:type==='tap'?630:350)*Math.exp(-(((j+1)/26)**2))
   else q[j]+=force*d*2*shape/(n*n*z*(1-z))
  }
 }
 if(prior){
  const len=Math.min(N,prior.q.length)
  q.set(prior.q.subarray(0,len));v.set(prior.v.subarray(0,len))
  if(prior.span!==note.length)transfer(q,v,prior.span,note.length)
  const retain=prior.span===note.length?.56:.31
  for(let j=0;j<N;j++){q[j]*=retain;v[j]*=retain}
  transferred=Math.hypot(...q)
 }
 excite(slap?'slap':k)
 const switchAt=Math.round(a.change*sr),returnAt=Math.round(a.up*sr)
 const lift=e.release_sample==null?Infinity:2*(e.release_sample-e.sample)
 if(lift<=0||lift<count*2&&lift<=switchAt&&leg)throw Error('Invalid support release')
 if(Number.isFinite(lift))a.release_sample=e.release_sample
 if(e.target_sample!=null){a.target_sample=e.target_sample;a.target_finger=e.target_finger}
 let released=false
 for(let i=0;i<count*2;i++){
  const t=i/sr
  if(i===lift){
   // Remove the fretting finger. Retain both modal coordinates projected onto
   // the open string. This is a lift, without the tangential pull-off impulse.
   const old=notes[a.target]
   note=notes[0]
   transfer(q,v,old.length,note.length)
   released=true
   rows=contacts(note,N)
   current=0
  }
  if(i===switchAt&&leg){
   const old=note;note=notes[a.target]
   transfer(q,v,old.length,note.length)
   transferred=Math.hypot(...q,...v.map((x,j)=>x/(tau*note.hz[j])))
   rows=contacts(note,N)
   excite(k)
  }
  if(k==='rhStop'&&i===Math.round(a.stop*sr)){
   for(let j=0;j<N;j++)v[j]-=95*force*Math.sin((j+1)*pi*(L-a.pos)/note.length)*Math.exp(-j/9)
  }
  if(k==='double'&&i===returnAt)excite('up')
  if(i%96===0||i===switchAt||i===returnAt||i===lift){
   const [f,,dx]=released?[0,0,0]:state(a,t);mm=dx
   const low=notes[Math.floor(f)],high=notes[Math.ceil(f)],frac=f%1
   const span=L-lerp(low.s,high.s,frac)
   if(k==='slide'&&Math.round(f)!==current){current=Math.round(f);rows=contacts(notes[current],N)}
   const bend=at(low.bends,Math.abs(mm))
   const excess=force*force*(pop||slap?.010:.0027)*Math.exp(-t/.049)
   const pitch=bend*(1+excess)
   freq=lerp(low.hz[0],high.hz[0],frac)*pitch
   for(let j=0;j<N;j++){
    const n=(j+1)*pi,hz=lerp(low.hz[j],high.hz[j],frac)*pitch,omega=tau*hz
    let loss=.59+.00075*hz+1.38e-6*hz*hz
    // Finite finger pad contact as the pressure rolls off the fret crown.
    // Each mode loses energy in proportion to its motion at the pad.
    const dt=(i-lift)/sr
    if(Math.abs(dt)<.016){
     const pad=(L-g.frets[a.target]+8)/span
     loss+=235*Math.cos(dt*pi/.032)**2*(.29+Math.sin(n*pad)**2)
    }
    if(k==='palm'&&!released)loss+=6+16*Math.sin(n*14/span)**2
    if(e.heel_sample!=null){
      const u=(i-2*(e.heel_sample-e.sample))/(sr*.054)
      if(u>0&&u<1)loss+=244*Math.sin(u*pi)**2*(.52+Math.sin(n*46/span)**2)
    }
    if(k==='ghost')loss+=32+21*Math.sin(n*.343)**2
    if(a.node&&(j+1)%a.node)loss+=245
    if(!released&&a.stop!=null&&t>=a.stop){
      const stopPosition=k==='rhStop'?(L-a.pos)/span:.045
      loss+=(k==='rhStop'?83:54)+Math.sin(n*stopPosition)**2*157
    }

    // Small, estimated neck and bridge resonances dissipate partial energy.
    const center=g.name==='4001'?118:138
    loss+=2.1/(1+((hz-center)/7)**2)+.85/(1+((hz-286)/18)**2)
    const env=Math.exp(-loss/sr)
    c[j]=env*Math.cos(omega/sr);s[j]=env*Math.sin(omega/sr)/omega;u[j]=-s[j]*omega*omega
    for(let b=0;b<2;b++){
     const pu=g.pickups[b]
     const gain=Math.sin(n*(L-pu.s)/span)*sinc(n*pu.aperture_mm*.5/span)
     ;(b?tap1:tap0)[j]=gain
    }
   }
  }
  if(i%1600===0)frames.push([t,released?0:state(a,t)[0],mm,freq,...q.slice(0,10)])
  if(i%200===0)traces.push(Array.from(q.slice(0,10)))
  let x=0,y=0
  for(let j=0;j<N;j++){
   const p=q[j]
   q[j]=p*c[j]+v[j]*s[j]
   v[j]=p*u[j]+v[j]*c[j]
   x+=q[j]*tap0[j];y+=q[j]*tap1[j]
  }
  if((slap||pop||k==='tap'||k==='pick'||k==='hammer'||force>.84)){
   for(const r of rows){
    let pos=r.gap
    for(let j=0;j<N;j++)pos+=q[j]*r.w[j]
    if(pos>=0)continue
    peakOverlap=Math.max(peakOverlap,-pos)
    let speed=0
    for(let j=0;j<N;j++)speed+=v[j]*r.w[j]
    if(speed>=0)continue
    const dv=-1.29*speed/r.norm
    for(let j=0;j<N;j++)v[j]+=r.w[j]*dv
    impacts++
   }
  }
  // Estimate magnetic flux from displacement relative to the string's rest gap.
  const phi=x/(1+.075*Math.max(-6,x)),psi=y/(1+.065*Math.max(-6,y))
  if(i>0&&i!==lift&&!(leg&&i===switchAt)&&!(k==='double'&&i===returnAt)){
   raw[0][i]=.001*sr*(phi-prev)
   raw[1][i]=.001*sr*(psi-prev2)
  }
  prev=phi;prev2=psi
 }
 const pair=raw.map(x=>down(x,count))

 if(a.stop!=null)for(let ch=0;ch<2;ch++)for(let j=0;j<count;j++)pair[ch][j]+=acoustic.raw[ch][j]
 return {a,mic:acoustic.mic,raw:pair,state:{q,v,span:notes[released?0:a.target].length},impacts,peakOverlap,transferred,frames,traces}
}
