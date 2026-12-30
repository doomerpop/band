// Independent mechanical path. Relative amplitude, no claim of calibrated SPL.
// x and s are in mm on the bass-side wing, z is the lacquer surface.
export const bodyTypes=['clap','knock','heel']
export const stops=['lhStop','rhStop']
export function contacts(g,k,velocity,offset=0){
 const s=(g.name==='4001'?798:858)+offset
 const width=1.24-.46*velocity
 const point=(x,y,dt,ms,weight,digit)=>({x,s:s+y,z:-13,dt,width:ms*.001*width,impulse:weight*velocity,digit})
 if(k==='clap')return [point(-121,0,0,2.8,.64,-1),point(-85,-25,.0018,.73,.34,1),point(-79,-7,.0028,.49,.43,2),point(-82,11,.0037,.62,.39,3),point(-92,29,.0053,.81,.31,4)]
 if(k==='knock')return [point(-93,-8,0,.48,.75,1)]
 if(k==='heel')return [point(-113,0,0,4.9,1.37,-1)]
 return []
}
const rate=48000,tau=Math.PI*2
// Normalized raised-sine force pulse into damped plate and cavity proxies.
// Each strike couples differently to the two sensing locations and to air.
export function percussion(g,a,count){
 const mic=new Float64Array(count),raw=[new Float64Array(count),new Float64Array(count)]
 const ric=g.name==='4001'
 const modes=ric?[109,174,239,357,493,721,935,1254,1737,2428,3856,5402,7660]:[83,141,211,296,424,584,844,1181,1583,2110,3124,4901,6852]
 const stop=stops.includes(a.style)
 const pulses=stop?[{x:0,s:a.style==='rhStop'?a.pos:g.frets[a.handFret],dt:a.stop,width:.0014,impulse:a.velocity*(a.style==='rhStop'?.21:.084)}]:a.hits
 const fingers=a.style==='clap'
 for(const hit of pulses){
  const n0=Math.round(hit.dt*rate),len=Math.max(2,Math.round(hit.width*rate)),v=hit.impulse
  const tap=hit.digit>0
  const force=new Float64Array(len)
  let sum=0
  for(let j=0;j<len;j++){force[j]=Math.sin(Math.PI*(j+.5)/len)**1.55;sum+=force[j]}
  for(let m=0;m<modes.length;m++){
   const f=modes[m],w=tau*f/rate
   const loss=(10+.017*f+(a.style==='heel'?17:0)+(stop?38:0))
   const r=Math.exp(-loss/rate),c=2*r*Math.cos(w),b=r*r
   const excitation=Math.cos((m%5+1)*Math.PI*(hit.x+151)/326)*Math.cos(Math.PI*(hit.s-(ric?775:829))*(1+m%4)/435)
   const radiation=(tap?.24:.39)*v*excitation*(tap?Math.min(1.34,.25+f/960):Math.min(1,330/f))
   let x=0,old=0
   const ns=.086*Math.cos((m+1)*.41),bs=.12*Math.cos((m+1)*.76)
   const end=Math.min(count,n0+Math.ceil(rate*12/loss))
   for(let j=n0;j<end;j++){
    const next=c*x-b*old+(j<n0+len?force[j-n0]*radiation/sum:0)
    const vel=next-x
    mic[j]+=vel;raw[0][j]+=ns*vel;raw[1][j]+=bs*vel
    old=x;x=next
   }
  }
  // Direct broadband radiation from skin contact, strongest on the fingers.
  let seed=(17329+Math.round(hit.s)*19+n0)>>>0,prev=0,low=0
  for(let j=0;j<Math.min(count-n0,len*8);j++){
   seed=(Math.imul(seed,1664525)+1013904223)>>>0
   const u=(seed/2147483648-1)*Math.exp(-j/(len*1.5))*Math.min(1,(j+1)/7)
   low+=(u-low)*(tap?.67:.21)
   mic[j+n0]+=(tap?(fingers?.9:.64):.2)*v*(low-prev)
   prev+=.17*(low-prev)
  }
 }
 return {mic,raw}
}
