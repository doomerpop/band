// Bass head voicing. Continuous, biased triode approximation and a cleaner
// push-pull stage. No component or artist-specific circuit claim.
import {biquad,filter,pickups,presets} from './rig.mjs'
const rate=48000,tau=2*Math.PI
const bell=(x,f,q,db)=>filter(x,biquad('peak',f,q,db))
const pole=f=>1-Math.exp(-tau*f/(rate*4))
const sinc=x=>x?Math.sin(x)/x:1
const taps=Array.from({length:129},(_,i)=>.222*sinc(.222*Math.PI*(i-64))*(.42-.5*Math.cos(tau*i/128)+.08*Math.cos(tau*i/64)))
export const warm={heat:.62,weight:.74,air:.57,sag:.57}
export function head(input,p=warm){
 const {heat,weight,sag}=p
 // Keep infrasonics out of the nonlinear section. Give the mids room for
 // harmonic growth rather than simply boosting the input bass.
 let x=filter(input,biquad('hp',24,.7))
 x=bell(x,215,.68,2.8*weight)
 const z=new Float64Array(4*x.length),y=new Float64Array(x.length)
 let bias=0,supply=0,core=0,leak=0
 const block=pole(21),sagUp=pole(13),sagDown=pole(1.7),iron=pole(152)
 const drive=1.4+heat*4,asym=.19+.27*heat,rest=Math.tanh(asym)
 for(let i=0;i<z.length;i++){
  let v=0
  for(let k=i%4;k<129;k+=4)v+=taps[k]*(x[(i+64-k)/4]||0)
  const grid=4*v*drive
  // Coupling capacitor removes the slowly moving operating point.
  let a=(Math.tanh(grid+asym)-rest)/(1-rest*rest)
  bias+=block*(a-bias);a-=bias
  const demand=a*a
  supply+=(demand>supply?sagUp:sagDown)*(demand-supply)
  const rail=1/(1+1.24*sag*supply)
  let q=rail*Math.tanh((.91+.32*heat)*a/rail)
  core+=iron*(q-core)
  q+=.24*(Math.tanh(core*1.8)-core)
  leak+=block*(q-leak)
  z[i]=(q-leak)*2/drive
 }
 for(let i=0;i<y.length;i++)for(let k=0;k<129;k++)y[i]+=taps[k]*(z[4*i+k-64]||0)
 if(p.cab===0||p.cab===false)return y
 // Damped cabinet and off-axis upper roll-off.
 x=filter(y,biquad('hp',37,.77))
 x=bell(x,98,.74,1.2+weight*2.1)
 x=bell(x,267,.85,1.5*weight)
 x=bell(x,875,.72,-1.8)
 x=bell(x,2140,.75,-(2.1+weight*2.7))
 return filter(x,biquad('lp',2850+1350*(1-weight),.63))
}
export function tube(raw,g,setup=presets.studio,mic=null,settings=warm){
 const [neck,bridge]=pickups(raw,g,setup)
 const x=neck.map((v,i)=>.31*((1-setup.mix)*v+setup.mix*bridge[i]))
 const y=voiced(x,g,settings)
 if(mic)for(let j=0;j<y.length;j++)y[j]+=mic[j]*settings.air
 return y
}
function voiced(x,g,settings){
 // Pickup-dependent front-end voicing for the two basses. Keep the unprocessed
 // pickups available before applying these trims.
 const ric=g.name==='4001'
 const input=bell(x,84,1.32,ric?3.2:4.4)
 let y=head(input,settings)
 y=bell(y,ric?1410:1030,ric?.87:1.3,-settings.weight*(ric?11.9:5.4))
 y=bell(y,ric?620:572,1.8,settings.weight*(ric?1.55:6.4))
 if(ric&&settings.cab!==0&&settings.cab!==false)y=filter(y,biquad('lp',2250,.69))

 return y
}
