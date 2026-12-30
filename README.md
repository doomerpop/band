# Band

Play a concert grand, four guitars, two basses and a drum kit in a browser. The player loads sounds for the visible keys and runs locally with Web Audio. All sounds, images and scripts are included.

## Play

Run `python3 serve.py` and open [the local player](http://127.0.0.1:8916/band/). Use `--port` to choose another port.

- Tap or drag across the keys, play chords with multiple fingers, or press the letters printed on the keys.
- Use the arrow keys to move through the range. Hold Space for sustain or click Sustain to latch it. Escape stops everything.
- Select MIDI to connect a controller in a browser with Web MIDI support. The controller supplies its own velocity. The sustain pedal uses CC64.
- Choose Atelier 22 for drum pads. A closed hi-hat cuts off the open hat.

| Instrument | Bank | Notes or pads |
| --- | --- | --- |
| Nocturne 274 | `piano` | A0–C8, five velocities per key |
| D-45 | `martin` | E2–C6, acoustic |
| Burst | `burst` | E2–D6, overdrive |
| Fireglo | `fireglo` | E2–C♯6, twelve strings |
| Strat | `strat` | E2–C♯6, clean |
| 4001 | `4001` | E1–D♯4, pick |
| Series II | `seriesii` | E1–G4, fingerstyle |
| Atelier 22 | `atelier` | 15 individual drum and cymbal hits |

The kit maps MIDI notes 36, 35, 37, 38, 48, 43, 41, 42, 46, 51, 53, 57, 49, 52 and 55 to pads 0–14 in display order.

## GitHub Pages

The static site is in [docs](docs). To publish, open **Settings → Pages**, choose **Deploy from a branch**, select **main** and **/docs**, then save. The player uses relative paths and works at `/band/`. No build or server code is required. Check the intended site visibility before enabling Pages. Anyone with site access can download the sound banks.

## Synthesis

[engines](engines) contains the offline instruments. The browser plays finite notes from those engines, crossfades the piano's velocity layers and applies gain and release in real time. It does not require Python, Node or a compiler. The guitar and bass banks use one articulation per note. The offline modules expose additional controls.

| Engine | Components |
| --- | --- |
| [Piano](engines/piano) | Hammer contact, coupled strings, soundboard and stereo cavity response |
| [Guitar](engines/guitar) | String motion, pickups, acoustic body and amplifier |
| [Bass](engines/bass) | Playing gestures, string and body motion, pickups and tube head |
| [Drums](engines/drums) | Contacts, shells, membranes, trapped air, cymbals and microphone mix |

### Render sounds

Use Python 3.11 or later with NumPy and SciPy, and FFmpeg with AAC and FLAC support. The piano and kit also need a C compiler named `cc`. The basses require Node.js. Run from the repository root on macOS or Linux.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r engines/requirements.txt
.venv/bin/python engines/render.py burst out --note 60
```

That writes `out/burst/60.flac`. Select MIDI note numbers for pitched instruments or a zero-based pad number for the kit. A piano file contains all five strikes in velocity order. The complete piano bank also includes `piano.json`, with the length of each layer in seconds and its gain per key, starting at A0.

To recreate all eight banks in a new directory, run the following loop. The renderer refuses to overwrite an existing instrument directory.

```sh
for bank in piano martin burst fireglo strat 4001 seriesii atelier
do
  .venv/bin/python engines/render.py "$bank" banks || break
done
```

Review the results before replacing the corresponding files in `docs/sounds/`. Keep the piano bank and its level table together.

### Test the player

With Node.js, Python 3 and Chrome installed, run `npm install --no-save --package-lock=false playwright` and `node test/player.cjs`. The test starts an isolated loopback server, checks sound through Web Audio, exercises the controls and verifies desktop and mobile layouts.
