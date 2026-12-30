export const presets={
 direct:{comp:0,drive:0,amp:false,cab:false,chorus:0,mix:.48,low:0,mid:0,high:0},
 studio:{comp:.61,drive:.06,amp:true,cab:true,chorus:0,mix:.46,low:2,mid:1,high:1},
 slap:{comp:.77,drive:.04,amp:true,cab:true,chorus:0,mix:.58,low:3,mid:-4,high:4},
 grit:{comp:.53,drive:.63,amp:true,cab:true,chorus:0,mix:.54,low:1,mid:3,high:-1},
 glass:{comp:.57,drive:.09,amp:true,cab:true,chorus:.46,mix:.4,low:0,mid:1,high:3}
}
const tau=2*Math.PI,rate=48000
export function filter(x,[b,a]){
 const y=new Float64Array(x.length)
 for(let j=0;j<x.length;j++){
  let v=b[0]*x[j]
  for(let i=1;i<a.length&&i<=j;i++)v+=b[i]*x[j-i]-a[i]*y[j-i]
  y[j]=v
 }
 return y
}
export function biquad(k,hz,q,db=0){
 const w=tau*hz/rate,c=Math.cos(w),d=Math.sin(w)/(2*q),A=10**(db/40)
 const b=k==='lp'?[.5*(1-c),1-c,.5*(1-c)]:k==='hp'?[.5*(1+c),-1-c,.5*(1+c)]:[1+d*A,-2*c,1-d*A]
 const a=k==='peak'?[1+d/A,-2*c,1-d/A]:[1+d,-2*c,1-d]
 return [b.map(x=>x/a[0]),a.map(x=>x/a[0])]
}
export function pickups(raw,g,p){
 return raw.map((x,i)=>{
  const z=g.pickups[i],cut=i?p.bridge:p.neck,q=i?p.bq:p.nq
  const coeff=z.tones?z.tones[Math.round(cut??88)]:biquad('lp',cut??z.cutoff,q==null?z.Q:10**(q/20))
  return filter(x,coeff)
 })
}
// Fourfold FIR interpolation around the asymmetric nonlinearity. Compensate delay.
const sinc=x=>x?Math.sin(x)/x:1
const fir=Array.from({length:97},(_,j)=>.222*sinc(.222*Math.PI*(j-48))*(.42-.5*Math.cos(tau*j/96)+.08*Math.cos(2*tau*j/96)))
function saturate(x,amount,amp){
 const z=new Float64Array(x.length*4),y=new Float64Array(x.length)
 for(let i=0;i<z.length;i++){
  let v=0
  for(let j=i%4;j<97;j+=4)v+=fir[j]*(x[(i+48-j)/4]||0)
  v*=4
  const wet=Math.tanh(v*(1+amount*17)+.12)-Math.tanh(.12)
  v=v*(1-amount*.87)+wet*.52*amount
  z[i]=amp?.84*Math.tanh(v*1.65):v
 }
 for(let i=0;i<y.length;i++)for(let j=0;j<97;j++)y[i]+=fir[j]*(z[4*i+j-48]||0)
 return y
}
export function rig(raw,g,p,mic=null){
 const [n,b]=pickups(raw,g,p)
 let x=n.map((v,i)=>.31*(v*(1-p.mix)+b[i]*p.mix))
 if(p.comp){
  let env=0
  for(let i=0;i<x.length;i++){
   const a=Math.abs(x[i]);env+=(a-env)*(a>env?.012:.00028)
   x[i]*=(1+p.comp*.6)/Math.max(1,env/.145)**(.82*p.comp)
  }
 }
 if(p.drive||p.amp)x=saturate(x,p.drive,p.amp)
 if(p.chorus){
  const dry=x.slice()
  for(let j=1100;j<x.length;j++){
   const t=j-840-156*Math.sin(tau*j*.81/rate),r=Math.floor(t)
   x[j]+=.55*p.chorus*((1-t+r)*dry[r]+(t-r)*dry[r+1]-dry[j])
  }
 }
 if(p.amp){
  for(const [f,q,h] of [[92,.76,p.low],[550,.81,p.mid],[2950,.71,p.high]])x=filter(x,biquad('peak',f,q,h))
  x=filter(x,biquad('hp',28,.73))
 }
 if(p.cab){
  x=filter(x,biquad('hp',43,.83))
  for(const [f,q,h] of [[80,1.24,2.6],[360,1.8,-1.4],[1340,1.6,1.9],[4200,2,-2]])x=filter(x,biquad('peak',f,q,h))
  x=filter(x,biquad('lp',5800,.68))
 }
 if(mic)for(let i=0;i<x.length;i++)x[i]+=mic[i]*(p.air??(p.amp?.64:0))
 return x
}
