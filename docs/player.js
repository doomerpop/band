const instruments = [
  ['piano', 'Nocturne 274', 'Concert grand', '88 keys · Five velocity layers', 21, 108, 48],
  ['martin', 'D-45', 'Acoustic guitar', 'Six strings · Dreadnought', 40, 84, 48],
  ['burst', 'Burst', 'Electric guitar', 'Six strings · Overdrive', 40, 86, 48],
  ['fireglo', 'Fireglo', 'Electric guitar', 'Twelve strings · Echo', 40, 85, 48],
  ['strat', 'Strat', 'Electric guitar', 'Six strings · Clean single coil', 40, 85, 48],
  ['4001', '4001', 'Electric bass', 'Four strings · Pick', 28, 63, 36],
  ['seriesii', 'Series II', 'Electric bass', 'Four strings · Fingerstyle', 28, 67, 36],
  ['atelier', 'Atelier 22', 'Drum kit', '15 pads · Stereo', 0, 14, 0]
].map(([id, name, type, detail, low, high, start]) => ({id, name, type, detail, low, high, start}))

const pads = ['Kick R','Kick L','Ghost','Snare','Rack','Floor','Low tom','Hi-hat','Open hat','Ride','Bell','Dark crash','Crash','China','Splash']
const drumMidi = [36,35,37,38,48,43,41,42,46,51,53,57,49,52,55]
const $ = id => document.getElementById(id)
const dialog = document.querySelector('dialog')
const compact = matchMedia('(max-width:680px)')
const note = n => ['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'][n%12] + (Math.floor(n/12)-1)
const isBlack = n => [1,3,6,8,10].includes(n%12)
const clamp = (x, min, max) => Math.max(min, Math.min(max, x))
let model, start, mapping, keys, statusTimer
const kit = () => model.id === 'atelier'
const label = n => kit() ? pads[n] : note(n)

function message(text, error = false) {
  clearTimeout(statusTimer)
  $('status').textContent = text
  $('status').classList.toggle('error', error)
  if (text) statusTimer = setTimeout(() => message(''), 5500)
}

// Keep the audio graph local to the first playing gesture.
let context, master, scope
function unlock() {
  if (!context) {
    context = new AudioContext({latencyHint:'interactive'})
    master = context.createGain()
    master.gain.value = $('volume').value / 100
    const limiter = context.createDynamicsCompressor()
    limiter.threshold.value = -9
    limiter.ratio.value = 10
    limiter.knee.value = 5
    limiter.attack.value = .002
    scope = context.createAnalyser()
    scope.fftSize = 2048
    master.connect(limiter).connect(scope).connect(context.destination)
  }
  if (context.state !== 'running') context.resume().catch(() => message('Tap a key to enable sound', true))
}

const cache = new Map()
let pianoLevels
async function fetchSound(path) {
  const response = await fetch('./sounds/' + path)
  if (!response.ok) throw Error(path + ' ' + response.status)
  return response
}
function sample(model, n) {
  const piano = model.id === 'piano'
  const path = model.id + '/' + n + (piano ? '.m4a' : '.flac')
  if (!cache.has(path)) {
    if (piano && !pianoLevels) {
      pianoLevels = fetchSound('piano.json').then(r => r.json()).catch(error => {
        pianoLevels = null
        throw error
      })
    }
    const data = fetchSound(path).then(r => r.arrayBuffer())
    const pending = Promise.all([data, piano ? pianoLevels : null]).then(([audio, levels]) => {
      return {audio, layer: levels?.[n-21]}
    }).catch(error => {
      cache.delete(path)
      throw error
    })
    cache.set(path, pending)
  }
  return cache.get(path)
}

// Pre-fetch compressed data for the visible register only. Decode on demand.
let view = 0
function warm(numbers) {
  const token = ++view
  async function next() {
    while (token === view && numbers.length) {
      try { await sample(model, numbers.shift()) }
      catch { if (token === view) message('Sound unavailable · tap to retry', true) }
    }
  }
  for (let i=0; i<4; i++) next()
}
const decoded = new Map()
async function bufferFor(entry) {
  if (!decoded.has(entry)) {
    const pending = context.decodeAudioData(entry.audio.slice(0)).catch(error => {
      decoded.delete(entry)
      throw error
    })
    decoded.set(entry, pending)
    if (decoded.size > 18) decoded.delete(decoded.keys().next().value)
  }
  return decoded.get(entry)
}

const voices = new Set(), held = new Map(), pedals = new Set()
function display() {
  const active = new Set([...voices].filter(v => !v.damping).map(v => v.n))
  for (const [n, key] of keys) key.classList.toggle('active', active.has(n))
  $('notes').textContent = [...active].slice(-4).map(label).join(' ')
  $('sustain').setAttribute('aria-pressed', String(pedals.size > 0))
}

function damp(v, immediate = false) {
  if (!v.gain) {
    v.released = true
    if (immediate) voices.delete(v)
    return
  }
  if (v.damping && !immediate) return
  v.damping = true
  const now = context.currentTime
  const at = immediate ? now : Math.max(now, v.start + .085)
  const decay = immediate ? .008 : .045
  v.gain.gain.cancelScheduledValues(now)
  v.gain.gain.setTargetAtTime(0, at, decay)
  v.sources.forEach(src => src.stop(at + decay*7))
}

function release(id) {
  const v = held.get(id)
  held.delete(id)
  if (v && !kit() && !pedals.size) damp(v)
  display()
}
function pedal(id, down) {
  if (kit()) return
  if (down) pedals.add(id)
  else pedals.delete(id)
  if (!pedals.size) {
    const pressed = new Set(held.values())
    for (const v of voices) if (!pressed.has(v)) damp(v)
  }
  display()
}
function stop() {
  for (const v of voices) damp(v, true)
  voices.clear()
  held.clear()
  pedals.clear()
  display()
}

async function play(id, n, velocity = Number($('velocity').value)) {
  if (n < model.low || n > model.high) return
  if (held.has(id)) release(id)
  if (kit() && n === 7) for (const v of voices) if (v.n === 8) damp(v, true)
  const v = {n, sources:[]}
  voices.add(v)
  if (!drawing) draw()
  held.set(id, v)
  display()
  try {
    unlock()
    const entry = await sample(model, n)
    if (!voices.has(v)) return
    const buffer = await bufferFor(entry)
    if (!voices.has(v)) return
    v.gain = context.createGain()
    v.gain.connect(master)
    v.start = context.currentTime
    function trigger(level, offset = 0, duration = buffer.duration) {
      if (level <= 0) return
      const src = context.createBufferSource()
      src.buffer = buffer
      const gain = context.createGain()
      gain.gain.value = level
      src.connect(gain).connect(v.gain)
      v.sources.push(src)
      src.onended = () => {
        v.sources.splice(v.sources.indexOf(src), 1)
        if (!v.sources.length) {
          voices.delete(v)
          if (held.get(id) === v) held.delete(id)
          display()
        }
      }
      src.start(v.start, offset, duration)
    }
    if (entry.layer) {
      const [length, scale] = entry.layer
      const levels = [20,44,70,97,125]
      let i = 1
      while (i < levels.length-1 && velocity > levels[i]) i++
      const f = clamp((velocity-levels[i-1])/(levels[i]-levels[i-1]), 0, 1)
      const gain = .84 * scale * Math.min(1, velocity/20)
      trigger(gain*(1-f), (i-1)*length, length-.008)
      trigger(gain*f, i*length, length-.008)
    } else {
      trigger((kit() ? .9 : .54)*velocity/127)
    }
    if (v.released) damp(v)
  } catch (error) {
    if (!voices.delete(v)) return
    if (held.get(id) === v) held.delete(id)
    console.error(error)
    message('Could not play ' + label(n) + ' · tap to retry', true)
    display()
  }
}

function layout(from) {
  const span = compact.matches ? 12 : 24
  start = clamp(from, model.low, Math.max(model.low, model.high-span))
  if (isBlack(start)) start++
  const end = kit() ? model.high : Math.min(start+span, model.high)
  const numbers = Array.from({length:end-start+1}, (_, i) => start+i)
  const whiteCount = numbers.filter(n => !isBlack(n)).length
  const letters = kit() ? 'qwertasdfgzxcvb' : 'zsxdcvgbhnjmq2w3er5t6y7ui'
  mapping = new Map()
  keys = new Map()
  $('surface').replaceChildren()
  $('surface').className = kit() ? 'pads' : ''
  $('surface').setAttribute('aria-label', kit() ? 'Drum pads' : 'Piano keyboard')
  $('lower').disabled = start === model.low
  $('higher').disabled = end === model.high
  $('range').textContent = note(start) + '–' + note(end)
  let whites = 0
  numbers.forEach((n, i) => {
    const key = document.createElement('button')
    const letter = letters[i]
    key.className = kit() ? 'pad' : 'key'
    key.dataset.n = n
    key.setAttribute('aria-label', label(n) + ' (' + letter.toUpperCase() + ')')
    key.innerHTML = '<span>' + letter.toUpperCase() + '</span>'
    if (kit()) key.append(label(n))
    else if (isBlack(n)) {
      key.classList.add('black')
      key.style.left = (whites - (n === end ? .31 : 0))/whiteCount*100 + '%'
      key.style.width = 62/whiteCount + '%'
    } else {
      if (n%12 === 0 || n === start) key.innerHTML += '<small>' + note(n) + '</small>'
      whites++
    }
    key.onclick = event => {
      if (event.detail !== 0) return
      play('access', n)
      setTimeout(() => { if (held.get('access')?.n === n) release('access') }, 450)
    }
    $('surface').append(key)
    mapping.set(letter, n)
    keys.set(n, key)
  })
  display()
  warm(numbers)
}

function select(index) {
  if (model) stop()
  model = instruments[index]
  $('picker').value = model.id
  for (const [i, button] of [...$('instruments').children].entries()) {
    button.setAttribute('aria-pressed', String(i === index))
  }
  $('name').textContent = model.name
  $('category').textContent = model.type
  $('detail').textContent = model.detail
  $('photo').src = './images/' + model.id + '.jpg'
  $('stage').className = kit() || ['piano','strat'].includes(model.id) ? '' : 'portrait'
  $('octave').hidden = $('sustain').hidden = kit()
  $('hint').textContent = kit() ? 'Tap a pad or press its letter to play.' :
    compact.matches ? 'Tap or slide across the keys to play.' : 'Play with the keys shown above.   ← →  octave   ·   Space  sustain'
  message('')
  layout(model.start)
}

for (const [i, item] of instruments.entries()) {
  const button = document.createElement('button')
  button.className = 'item'
  button.innerHTML = '<img alt="" src="./images/' + item.id + '.jpg"><span><b>' +
    item.name + '</b><small>' + item.type + '</small></span>'
  button.onclick = () => select(i)
  $('instruments').append(button)
  $('picker').add(new Option(item.name + '  ·  ' + item.type, item.id))
}
$('picker').onchange = event => { select(event.target.selectedIndex); event.target.blur() }
$('lower').onclick = () => layout(start-12)
$('higher').onclick = () => layout(start+12)
$('sustain').onclick = () => pedal('latch', !pedals.has('latch'))
$('stop').onclick = stop
$('help').onclick = () => { stop(); dialog.showModal() }
compact.onchange = () => select(instruments.indexOf(model))
for (const slider of [$('volume'), $('velocity')]) {
  slider.oninput = () => {
    slider.style.setProperty('--value', slider.value/slider.max*100 + '%')
    $('strength').value = $('velocity').value
    if (master) master.gain.setTargetAtTime($('volume').value/100, context.currentTime, .01)
  }
  slider.oninput()
}
select(0)

const surface = $('surface')
function touch(event) {
  const key = document.elementFromPoint(event.clientX,event.clientY)?.closest('[data-n]')
  const n = key ? Number(key.dataset.n) : undefined
  if (held.get(event.pointerId)?.n === n) return
  release(event.pointerId)
  if (key) play(event.pointerId, n)
}
surface.onpointerdown = event => {
  if (event.button !== 0) return
  event.preventDefault()
  surface.setPointerCapture(event.pointerId)
  touch(event)
}
surface.onpointermove = event => {
  if (surface.hasPointerCapture(event.pointerId)) touch(event)
}
surface.onlostpointercapture = event => release(event.pointerId)
surface.oncontextmenu = event => event.preventDefault()
window.onblur = stop
window.onkeydown = event => {
  if (dialog.open || event.altKey || event.ctrlKey || event.metaKey || event.target.tagName === 'SELECT') return
  const key = event.key.toLowerCase()
  if (event.target.tagName === 'INPUT' && key.startsWith('arrow')) return
  if (mapping.has(key) || event.code === 'Space' || ['arrowleft','arrowright'].includes(key)) event.preventDefault()
  if (event.repeat) return
  if (mapping.has(key)) play(event.code, mapping.get(key))
  if (event.code === 'Space') pedal('space', true)
  if (key === 'escape') stop()
  if (!kit() && key === 'arrowleft') $('lower').click()
  if (!kit() && key === 'arrowright') $('higher').click()
}
window.onkeyup = event => {
  if (event.code === 'Space') pedal('space', false)
  if (held.has(event.code)) release(event.code)
}

let midi
const ports = new Set()
function connect() {
  stop()
  for (const port of ports) port.onmidimessage = null
  ports.clear()
  if (midi) {
    for (const port of midi.inputs.values()) {
      if (port.state !== 'connected') continue
      ports.add(port)
      port.onmidimessage = ({data:[status,n,value]}) => {
        const cmd = status & 240
        const id = port.id + '/' + (status & 15) + '/' + n
        if (cmd === 144 && value) play(id, kit() ? drumMidi.indexOf(n) : n, value)
        if (cmd === 128 || (cmd === 144 && !value)) release(id)
        if (cmd === 176 && n === 64) pedal(id, value >= 64)
        if (cmd === 176 && [120,123].includes(n)) stop()
      }
    }
  }
  $('midi').setAttribute('aria-pressed', String(!!midi))
  message(!midi ? 'MIDI off' : ports.size ? 'MIDI connected' : 'Waiting for a MIDI input')
}
$('midi').onclick = async () => {
  if (!navigator.requestMIDIAccess) return message('Web MIDI is unavailable in this browser', true)
  try {
    if (midi) {
      midi.onstatechange = null
      midi = null
    } else {
      unlock()
      midi = await navigator.requestMIDIAccess()
      midi.onstatechange = connect
    }
    connect()
  } catch { message('MIDI access unavailable', true) }
}

const canvas = document.querySelector('canvas')
const pen = canvas.getContext('2d')
const wave = new Float32Array(2048)
let drawing = false
function draw() {
  drawing = voices.size > 0 || (scope && wave.some(x => x !== 0))
  if (scope) scope.getFloatTimeDomainData(wave)
  pen.clearRect(0,0,380,86)
  pen.beginPath()
  for (let x=0; x<380; x++) {
    const y = 43 - clamp(wave[x*4] * 125, -42, 42)
    pen.lineTo(x, y)
  }
  pen.strokeStyle = '#ff7c4b'
  pen.lineWidth = 2.5
  pen.stroke()
  if (drawing) requestAnimationFrame(draw)
}
draw()
