import { readFileSync } from 'node:fs'
import { gesture } from './voice.mjs'
import { tube } from './warm.mjs'

const setups = JSON.parse(readFileSync(new URL('./setup.json', import.meta.url)))
const [id, note] = process.argv.slice(2)
const g = setups[id]
const string = Math.min(3, Math.floor((note - 28) / 5))
const fret = note - 28 - 5 * string
const { raw, mic } = gesture(g, {
  style: id === '4001' ? 'pick' : 'finger',
  string, fret, velocity: .76, duration: 3.6, length: 172800
})
for (const lane of raw) {
  for (let j = 0; j < lane.length; j++) lane[j] *= .56
}
const y = tube(raw, g, undefined, mic, {heat: .49, weight: .62, air: .52, sag: .39})
process.stdout.write(Buffer.from(Float32Array.from(y).buffer))
