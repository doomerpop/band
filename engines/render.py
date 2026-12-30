"""Render one instrument into a new directory, with no network or existing sounds."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy import signal as sp

ROOT = Path(__file__).resolve().parent
MODELS = {
    "piano": ("piano", 21, 108),
    "atelier": ("drums", 0, 14),
    "martin": ("guitar", 40, 84),
    "burst": ("guitar", 40, 86),
    "fireglo": ("guitar", 40, 85),
    "strat": ("guitar", 40, 85),
    "4001": ("bass", 28, 63),
    "seriesii": ("bass", 28, 67),
}


def piano():
    from sound import board, radiate

    keys = json.loads((ROOT / 'piano/scale.json').read_text())
    with np.load(ROOT / 'piano/cavity.npz') as data:
        zones, ir = data['zones'], data['ir']
    paths = np.array([
        sum(sp.fftconvolve(h, board(a, b)[None, :], axes=1)
            for b, h in zip(zones, ir)) for a in zones
    ])
    hp = sp.butter(2, 45, fs=48000, btype='highpass', output='sos')

    def play(n):
        k = keys[n - 21]
        d = np.linalg.norm(zones - np.array(k['wires'][0]['bridge']) / 1000, axis=1)
        w = 1 / (.09 + d)**3
        path = (paths * (w / w.sum())[:, None, None]).sum(axis=0)
        seconds = 7 if n <= 45 else 5 if n <= 66 else 3 if n <= 88 else 2
        size = seconds * 48000
        notes = []
        for v in [20, 44, 70, 97, 125]:
            event = dict(v=v, soft=0, time=0, end=seconds)
            x, _, _ = radiate(k, event, size, 0.)
            stereo = sp.fftconvolve(path, x[None, :], axes=1)
            x = sp.sosfilt(hp, stereo, axis=1)[:, 32:size+32].T
            def bright(hz):
                f = sp.butter(1, hz, fs=48000, btype='highpass', output='sos')
                return sp.sosfilt(f, x, axis=0)
            x += .36 * bright(910) + .55 * bright(3450)
            x[-12000:] *= np.cos(np.linspace(0, np.pi/2, 12000))[:, None]**2
            notes.append(sp.resample_poly(x, 2, 3, axis=0))
        return np.vstack(notes)
    return play


def guitar(name):
    from sound import voice, load, rig, describe, cutoff
    from body_sound import soundboard, paths
    from structure import stratocaster

    g = stratocaster() if name == 'strat' else describe(name.capitalize())
    acoustic = name == 'martin'
    if acoustic:
        impulses = soundboard(g)[0]

    def play(n):
        tuning = [40, 45, 50, 55, 59, 64]
        i = max(i for i, m in enumerate(tuning) if n >= m)
        event = dict(fret=n-tuning[i], velocity=.78, bend=[[0, 0]], frame=0,
                     duration=216, pick_mm=124 if acoustic else 96, course=6-i)
        feed = np.zeros((6 if acoustic else 2, 216 * 800))
        for w in g['strings']:
            if w['course'] != 6-i:
                continue
            delay = 84 if w['id'].endswith('mate') else 0
            y = voice(g, w, event, np.random.default_rng([n, delay]))[0]
            if acoustic:
                feed[i] = y[0]
            else:
                feed[:, delay:] += y[:, :feed.shape[1]-delay]
        if acoustic:
            return paths(feed, impulses)[0]
        mix = .8 if name == 'strat' else .35
        x = sum(load(y, pk) * a for y, pk, a in zip(feed, g['pickups'], [mix, 1-mix]))
        x = sp.fftconvolve(x, cutoff(48000), mode='same')
        return x if name == 'strat' else rig(x * .6/abs(x).max(), name == 'fireglo')
    return play


def drums():
    from sound import sources
    from stage import record, submixes, render_mix
    from bandlimit import softclip

    hits = json.loads((ROOT / 'drums/hits.json').read_text())

    def play(n):
        emit = sources([hits[n]], 3.6)[0]
        mix = softclip(render_mix(submixes(record(emit))) * .87)
        mix *= .87 / max(.93, abs(mix).max())
        return (np.clip(mix, -1, 1) * 32767).round()[480:]
    return play


def bass(name, n):
    model = 'SeriesII' if name == 'seriesii' else '4001'
    raw = subprocess.check_output(['node', ROOT / 'bass/render.mjs', model, str(n)])
    return np.frombuffer(raw, dtype=np.float32).astype(float)


def encode(path, x, rate, options):
    subprocess.run([
        'ffmpeg', '-v', 'error', '-n', '-f', 'f32le', '-ar', str(rate),
        '-ac', str(1 if x.ndim == 1 else 2), '-i', '-', '-map_metadata', '-1',
        '-fflags', '+bitexact', *options, path,
    ], input=x.astype('<f4').tobytes(), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('instrument', choices=MODELS)
    parser.add_argument('output', type=Path, help='Bank parent directory')
    parser.add_argument('--note', type=int, help='Just this MIDI note or pad index')
    args = parser.parse_args()
    name = args.instrument
    family, low, high = MODELS[name]
    notes = range(low, high + 1)
    if args.note is not None:
        if args.note not in notes:
            parser.error(f'Expected a number from {low} to {high}')
        notes = [args.note]
    dest = args.output / name
    dest.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT / family))
    if family == 'piano':
        play = piano()
    elif family == 'drums':
        play = drums()
    elif family == 'guitar':
        play = guitar(name)
    else:
        play = lambda n: bass(name, n)

    levels = []
    for n in notes:
        x = play(n)
        if family != 'piano':
            x[-9600:] *= np.linspace(1, 0, 9600).reshape((-1,) + (1,)*(x.ndim-1))**2
        peak = abs(x).max()
        if not np.isfinite(peak) or peak < 1e-8:
            raise ValueError(f'Invalid signal at {n}')
        if family == 'piano':
            levels.append([len(x)//160000, round(float(peak/.85), 5)])
            encode(dest / f'{n}.m4a', x*.85/peak, 32000,
                   ['-c:a', 'aac', '-b:a', '96k', '-movflags', '+faststart'])
        else:
            level = (.35 if n == 2 else .8) if family == 'drums' else .76
            encode(dest / f'{n}.flac', x*level/peak, 48000,
                   ['-ar', '32000', '-sample_fmt', 's16'])
        print(name, n, flush=True)
    if family == 'piano' and args.note is None:
        (args.output / 'piano.json').write_text(json.dumps(levels) + '\n')


if __name__ == '__main__':
    main()
