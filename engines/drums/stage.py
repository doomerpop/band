"""Stage capture. A microphone receives every external radiator, including spill."""

from functools import lru_cache
from itertools import product
from math import cos, sin
import numpy as np
from scipy import signal as s, fft
from rig import MICS, pos, opening
from layout import drums, plates

R = 48000
C = 343.2
IR = 4608
FLOOR = np.array([-6.65, -3.8, 0.0])
SIZE = np.array([13.3, 19.0, 7.8])


def xyz(k):
    return np.array(pos(k))


def unit(x):
    return x / np.linalg.norm(x)


def filt(x, cut, typ="high", order=2):
    return s.sosfilt(s.butter(order, cut, btype=typ, fs=R, output="sos"), x, axis=0)


@lru_cache(None)
def emitter(name):
    k, _, part = name.partition(".")
    if k in plates:
        r = plates[k][0] * 0.0127
        a = plates[k][2]
        return xyz(k), np.array([0, -sin(a), cos(a)]), r
    d = drums[k][1] * 0.0254
    r = drums[k][0] * 0.0127
    axis = np.array(pos(k, 0, 0, 1)) - xyz(k)
    if part == "bottom" or part == "wires":
        return np.array(pos(k, 0, 0, -d)), -axis, r
    if part == "shell":
        return np.array(pos(k, 0, 0, -0.5 * d)), axis, r
    if part == "vent":
        if k == "kick":
            direction = -axis
        else:
            direction = np.array(opening(k)) - np.array(pos(k, 0, 0, -0.72 * d))
        return np.array(opening(k)), unit(direction), 0.051 if k == "kick" else 0.005
    return xyz(k), axis, r * 0.36 if part == "tip" else r


def arrival(name, key):
    return np.linalg.norm(emitter(name)[0] - np.array(MICS[key].point)) / C


# Direct sound plus first and second image paths in a stage and auditorium.
IMAGES = np.array([v for v in product(range(-2, 3), repeat=3) if sum(abs(i) for i in v) <= 2])


def images():
    a = IMAGES
    sign = np.where(a % 2, -1.0, 1.0)
    shift = FLOOR + (a + (a % 2)) * SIZE - sign * FLOOR
    reflect = np.prod(np.where(a < 0, [0.47, 0.36, 0.69], [0.47, 0.19, 0.41]) ** abs(a), axis=1)
    return sign, shift, reflect


SIGN, SHIFT, REFLECT = images()


@lru_cache(None)
def path(name, key):
    k, _, part = name.partition(".")
    mic = MICS[key]
    point = np.array(mic.point)
    aim = unit(np.array(mic.aim) - point)
    centre, axis, radius = emitter(name)
    ray = centre * SIGN + SHIFT - point
    dist = np.linalg.norm(ray, axis=1)
    direction = ray / dist[:, None]
    angle = direction @ aim
    src = np.sum(-direction * (axis * SIGN), axis=1)
    # Reduced aperture directivity, rear shadow and finite near-field gain.
    directivity = 0.08 + 0.92 * np.maximum(0, 1 - mic.pattern + mic.pattern * angle)
    if part == "shell":
        radiation = 0.8 - 0.45 * src**2
    elif k in plates:
        radiation = 0.33 + 0.67 * abs(src)
    else:
        radiation = 0.15 + 0.85 * np.maximum(0, src) ** 0.67
    radial = 0.235 / np.hypot(dist, 0.53 * radius)
    # Reflection paths are darkened separately. Spill arrives via the
    # physical geometry and pattern. Kick-in is shielded by two skins.
    gain = radial * directivity * radiation * REFLECT
    if key == "Kick In":
        gain *= 0.075 if k != "kick" else 0.49
    if key == "Kick In" and part == "tip":
        gain *= 2.9
    if k in plates:
        gain *= 1.86
    if part == "vent":
        gain *= 0.45
    if part == "wires":
        gain *= 1.94
    if part == "tip":
        gain *= 1.52
    # Eighth-order path length interpolation is avoided. Sinc keeps timing
    # below one sample without a splice at the propagation boundary.
    kernel = np.zeros((3, IR))
    for j, (d, g) in enumerate(zip(dist, gain)):
        at = d * R / C
        sample = round(at)
        if sample >= IR - 32:
            continue
        delta = np.arange(-32, 33) + sample - at
        fir = 0.883 * np.sinc(0.883 * delta) * np.kaiser(65, 10.3)
        band = 0 if j == 0 and angle[j] > 0.34 and src[j] > -0.1 else 1 if j == 0 else 2
        kernel[band, max(0, sample - 32) : sample + 33] += g * fir[max(0, 32 - sample) :]
    return kernel[0] + filt(kernel[1], 6100, "low") + filt(kernel[2], 4300, "low")


def shelf(x, f, db, high=True):
    low = filt(x, f, "low", 1)
    return x + (10 ** (db / 20) - 1) * ((x - low) if high else low)


def bell(x, f, q, db):
    b, a = s.iirpeak(f, q, fs=R)
    return x + (10 ** (db / 20) - 1) * s.lfilter(b, a, x, axis=0)


def capsule(x, model):
    # Estimates for microphone families, applied before console processing.
    hp, lp, presence, gain = dict(
        boundary=(37, 16600, 4250, 3.8),
        large=(23, 12000, 3050, 1.7),
        dynamic=(49, 14300, 4600, 3.2),
        pencil=(58, 18900, 8550, 1.6),
        overhead=(38, 19500, 11100, 1.2),
        room=(32, 18300, 6300, 0.7),
    )[model]
    y = filt(x, [hp, lp], "band")
    return bell(y, presence, 1.3, gain)


def diffuse(seed):
    # Diffuse return only after early reflections. Shorter high-band decay.
    t = np.arange(round(R * 1.85)) / R
    rng = np.random.default_rng(8600 + seed)
    x = np.zeros(len(t))
    for lo, hi, t60 in [(44, 340, 1.52), (340, 3400, 1.15), (3400, 15700, 0.69)]:
        x += filt(rng.normal(size=len(t)), [lo, hi], "band") * np.exp(-6.91 * t / t60)
    x *= np.clip((t - 0.027) / 0.022, 0, 1)
    return x / np.linalg.norm(x)


def record(emit):
    """Return synchronous, unprocessed pre-fader microphone channels."""
    n = len(next(iter(emit.values())))
    length = fft.next_fast_len(n + IR - 1)
    outputs = {k: np.zeros(length // 2 + 1, dtype="complex64") for k in MICS}
    diffuse_in = np.zeros(n)
    for name, x in emit.items():
        if name.endswith(".gas"):
            continue
        spec = fft.rfft(x.astype("f"), length)
        diffuse_in += x * (1.15 if name in plates else 0.54)
        for key in MICS:
            outputs[key] += spec * fft.rfft(path(name, key).astype("f"), length)
    result = {}
    for j, (key, mic) in enumerate(MICS.items()):
        x = fft.irfft(outputs.pop(key), length)[:n].astype("d")
        if key == "Kick In" and "kick.gas" in emit:
            # Interior tap shares exact coordinates with the coupled pressure solver.
            x += emit["kick.gas"] * 0.00225
        wet = 0.095 if mic.focus == "room" else 0.024 if mic.focus == "overhead" else 0.006
        x += wet * s.oaconvolve(diffuse_in, diffuse(j))[:n]
        result[key] = capsule(x, mic.model)
    return result


TRIM = {
    "Kick In": 1.4,
    "Kick Out": -5.8,
    "Snare Top": 1.5,
    "Snare Bottom": -4.5,
    "Rack": -1.0,
    "Floor 14": -2.8,
    "Floor 16": -1.0,
    "Hat": -5.8,
    "OH L": 2.5,
    "OH R": 2.5,
    "Room L": -3.0,
    "Room R": -3.0,
}


def channel(x, name):
    if name == "Kick In":
        x = bell(bell(x, 300, 0.84, -5.5), 3570, 1.3, 4.8)
    elif name == "Kick Out":
        x = bell(filt(x, 5400, "low"), 65, 1.2, 1.8)
    elif name == "Snare Top":
        x = shelf(bell(bell(x, 360, 3.1, -6.2), 196, 1.9, 2.0), 5800, 3.0)
    elif name == "Snare Bottom":
        x = shelf(filt(x, 560, "high", 2), 5300, 2.0)
    elif name == "Hat":
        x = shelf(bell(filt(x, 490), 3500, 0.95, -2.8), 6400, 5.0)
    elif name.startswith("OH"):
        x = shelf(bell(filt(x, 167), 3100, 1.25, -2.5), 7300, 4.3)
    elif name.startswith("Room"):
        x = filt(x, 68)
    else:
        x = shelf(bell(filt(x, 53), 510, 0.9, -3.5), 5800, 2.0)
    return x * 10 ** (TRIM[name] / 20) * MICS[name].polarity


def submixes(raw):
    y = {k: np.zeros((len(next(iter(raw.values()))), 2)) for k in ["Close", "Overheads", "Room"]}
    for name, x in raw.items():
        pan = MICS[name].pan
        key = "Room" if name.startswith("Room") else "Overheads" if name.startswith("OH") else "Close"
        y[key] += channel(x, name)[:, None] * np.sqrt(np.array([1 - pan, 1 + pan]) * 0.5)
    return y


def compress(x, threshold, ratio, attack=0.008, release=0.105):
    # Linked feed-forward RMS detector and soft knee.
    level = np.mean(x**2, axis=1)

    def smooth(data, tau):
        alpha = np.exp(-1 / (R * tau))
        return s.lfilter([1 - alpha], [1, -alpha], data)

    db = 10 * np.log10(np.maximum(smooth(level, attack), 1.0e-12))
    above = np.logaddexp(0, (db - threshold) / 2) * 2
    attenuation = above * (1 - 1 / ratio)
    reduction = np.maximum(attenuation, smooth(attenuation, release))
    return x * 10 ** (-reduction[:, None] / 20)


def render_mix(stems):
    close = compress(stems["Close"], -13, 2.1)
    stage = compress(stems["Room"], -27, 3.2, 0.004, 0.15)
    mix = close + stems["Overheads"] * 0.94 + stage * 0.87
    return compress(filt(mix, 29), -13, 1.55, 0.014, 0.16)
