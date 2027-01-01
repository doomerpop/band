"""Offline contact renderer."""

from pathlib import Path
import ctypes as ct
import subprocess
import tempfile
import numpy as np
from scipy import signal as s
from math import floor, pi
from layout import drums, plates
from stage import xyz
import bronze
from structure import evolve, Treatment, settings, vent

src = Path(__file__).resolve().parent

from bandlimit import attack

R = 48000
H = 192000
F = ct.c_double
A = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
with tempfile.TemporaryDirectory() as t:
    lib = Path(t) / "kit.so"
    subprocess.run(
        [
            "cc",
            "-O3",
            "-ffast-math",
            "-shared",
            "-fPIC",
            str(src / "contact.c"),
            str(src / "drum.c"),
            "-o",
            str(lib),
            "-lm",
        ],
        check=True,
    )
    c = ct.CDLL(str(lib))
for fun, params in [
    (c.contact, [ct.c_int] * 2 + [F] * 6 + [A] * 3),
    (c.ring, [ct.c_int] * 2 + [A] * 5),
    (c.snare, [ct.c_int, F, A, A, A]),
]:
    fun.argtypes = params
    fun.restype = None


def rotation(f, d, t):
    w = f * 2 * pi
    return (
        np.exp(-d * t) * np.cos(w * t),
        np.exp(-d * t) * np.sin(w * t) / w,
        np.exp(-d * t) * np.sin(w * t) * w,
    )


def solve(e, hz=H, memory=None):
    k = e["name"]
    speed = e["v"]
    r = e["r"]
    if not (0 <= speed <= 15 and 0 <= r <= 1):
        raise ValueError(e)
    if k in drums:
        if memory is not None:
            raise ValueError("Use evolve() for continuous drum motion")
        return evolve(c, [e], 0, hz, listen=False)[0][0]
    else:
        f = np.array([109.0, 294, 474, 740, 1230, 2200, 3550, 5200, 8100]) * 20 / plates[k][0]
        b = np.sqrt(1 + np.arange(len(f))) * (0.56 + r) * 0.92
        loss = f * 0.013 + 4
        mass, K, p, L = 0.023, 8.5e7, 1.5, 0.12
    modes = np.array([b, *rotation(f, loss, 1 / hz)]).T.copy()
    state = np.zeros((2, len(f)))
    if memory is not None and k in memory:
        last, state, scale = memory[k]
        if scale != e.get("depth_scale", 1.0):
            raise ValueError("Cannot change depth mid-take")
        dt = e["t"] - last
        if dt < 0:
            raise ValueError("overlapping contacts on " + k)
        co, si, wi = rotation(f, loss, dt)
        x, v = state.copy()
        state[:] = co * x + si * v, co * v - wi * x
    trace = np.zeros((int(hz * (0.023 if k == "kick" else 0.014)), 6))
    c.contact(len(trace), len(f), 1 / hz, mass, speed, K, p, L, modes, state, trace)
    if memory is not None:
        memory[k] = e["t"] + len(trace) / hz, state, e.get("depth_scale", 1.0)
    return trace


def ring(n, f, weight, d, phase=0.0):
    ok = (f < 19300) & (f > 20)
    w = f[ok] * 2 * pi / R
    z = np.exp(-d[ok] / R + 1j * w)
    u = (weight * np.exp(1j * phase))[ok]
    y = np.zeros(n)
    c.ring(n, len(w), z.real.copy(), z.imag.copy(), u.real.copy(), -u.imag.copy(), y)
    return y


def filt(x, freq, typ="high", order=2, rate=R):
    return s.sosfilt(s.butter(order, freq, btype=typ, fs=rate, output="sos"), x)


def conv(x, y):
    return s.oaconvolve(x, y)[: len(y)]


def contact_tone(e, force):
    """Compact beater or tip knock and unresolved contact roughness."""
    k = e["name"]
    n = round(R * 0.093)
    rng = np.random.default_rng(374 + list(drums).index(k))
    f = np.geomspace(650, 14400, 91) * rng.uniform(0.96, 1.04, 91)
    ir = ring(n, f, rng.normal(size=len(f)), 122 + 0.015 * f)
    rough = np.random.default_rng(
        int(round((e["r"] * 23833 + e["v"] * 121.77 + e["theta"] * 51) * 1037)) % 2**32
    )
    force_n = force * R
    env = np.sqrt(np.maximum(0, filt(np.pad(force_n**2, (0, n - len(force_n))), 151, "low", 1)))
    texture = filt(rough.normal(size=n), [1750, 12400], "band")
    knock = conv(filt(force_n, 1450), ir)
    return env * texture * (0.00183 if k == "kick" else 0.0026) + knock * (
        0.00010 if k == "kick" else 0.00016
    )


def wires(bot, origin):
    rng = np.random.default_rng(307)
    rough = np.random.default_rng(1701)
    n = len(bot)
    skin = s.resample_poly(bot, 4, 1)
    w = np.zeros_like(skin)
    props = np.array(
        [
            rng.uniform(1150, 1880, 20) ** 2 * 39.48,
            rng.uniform(0.000002, 0.000027, 20),
            rng.uniform(4800, 8400, 20) ** 2 * 39.48,
        ]
    ).T.copy()
    c.snare(len(w), 1 / H, skin, props, w)
    w = s.resample_poly(w, 1, 4)
    buzz = filt(w, 1600)
    # Unresolved coil contact roughness follows local wire acceleration.
    env = np.sqrt(np.maximum(0, filt(buzz**2, 210, "low", 1)))
    coil = np.sqrt(
        np.maximum(0, s.lfilter([1 - np.exp(-1 / (0.018 * R))], [1, -np.exp(-1 / (0.018 * R))], env**2))
    )
    texture = np.zeros(n)
    texture[origin:] = rough.standard_normal(n - origin)
    return 0.00000132 * filt(
        0.32 * buzz + (0.41 * env + 0.53 * coil) * texture,
        [720, 12000],
        "band",
    )


def stick(e, force):
    """Wood contact and bell flexure from the actual 192 kHz compression."""
    k = e["name"]
    n = round(R * 0.53)
    # Bending spectrum of a free length of tapered wood, with grip losses.
    hickory = np.array([4.73, 7.853, 10.996, 14.137, 17.28, 20.42, 23.56, 26.7])
    f = hickory**2 / (2 * pi * 0.373**2) * 0.00325 * np.sqrt(13.1e9 / 755)
    g = ring(n, f, np.array([0.085, 0.15, 0.42, 0.57, 0.47, 0.71, 0.6, 0.35]), 0.026 * f + 145)
    # A stiff dome concentrates the lower angular overtones at the bell.
    # Estimate scale from bending speed and bell radius, with curvature correction.
    plate = bronze.spectrum(k)
    scale = plate.rigidity / (2 * pi * (plate.radius * 0.235) ** 2)
    bell = np.exp(-((e["r"] / 0.304) ** 4))
    fs = scale * np.array([7.4, 9.2, 14.1, 16.25, 19.64, 25.13, 28.3, 37.4])
    bump = ring(n, fs, np.array([0.35, 0.22, 0.75, 0.68, 0.59, 0.56, 0.27, 0.33]), 18 + 0.004 * fs)
    attack_ir = g * (1.48 if k == "ride" else 0.84) + bell * bump * (0.86 if k == "ride" else 0.51)
    return conv(force, attack_ir)


def sources(events, duration, treatment=Treatment(), diagnostics=None):
    """Radiating surface signals before microphone placement and mixing."""
    count = round(R * duration)
    if not events:
        raise ValueError("No contacts")
    groups = {}
    for i, e in enumerate(events):
        if not (
            0 <= e["t"] < duration
            and 0 <= e.get("open", 0) <= 1
            and 0 <= e["r"] <= 1
            and 0 < e["v"] <= 15
        ):
            raise ValueError(e)
        if i and e["t"] < events[i - 1]["t"]:
            raise ValueError("Events out of order")
        groups.setdefault(e["name"], []).append(e)
    memory = {}
    emit = {}
    taps = {}
    records = {}

    def add(k, j, y):
        if k not in emit:
            emit[k] = np.zeros(count)
        first = max(0, j)
        last = min(count, j + len(y))
        if last > first:
            emit[k][first:last] += y[first - j : last - j]

    for k, hits in groups.items():
        if k in drums:
            t = hits[0]["t"]
            dur = min(duration - t, hits[-1]["t"] - t + drums[k][-1] * 1.55 + 0.3)
            traces, raw, lost = evolve(c, hits, dur, treatment=treatment)
            j = floor(t * R)

            # Place the whole continuous performance on the output clock
            # with both wings of the 4:1 fractional delay filter.
            def lane(i):
                y = attack(raw[:, i], t * R - j)
                a = np.zeros(count)
                lo = max(0, j - 32)
                hi = min(count, j - 32 + len(y))
                if hi > lo:
                    a[lo:hi] = y[lo - j + 32 : hi - j + 32]
                return a

            upper, lower, gas, wall, air = map(lane, range(5))
            taps[k] = gas
            if diagnostics is not None:
                diagnostics[k] = dict(
                    vent_J=float(lost[0]),
                    felt_J=float(lost[1]),
                    max_air_m_s=float(np.max(abs(air))),
                    shell_rms_m_s=float(wall.std()),
                    peak_stiffening_fraction=float(raw[:, 6].max()),
                )
            if k == "snare":
                snare_displacement = lane(5)
            del raw
            # Reduced radiation transfer for each outward face velocity.
            high = dict(kick=35, snare=113, rack=80, floor=55, low=42)[k]
            gain = dict(kick=0.61, snare=0.66, rack=0.79, floor=0.46, low=0.46)[k]
            emit[k] = gain * filt(upper, [high, 4800], "band", 1)
            emit[k + ".bottom"] = gain * filt(lower, [high, 3100], "band", 1)
            emit[k + ".shell"] = filt(wall * 12.0, [85, 8700], "band")
            area, _ = vent(settings(k))
            emit[k + ".vent"] = filt(air * area / (pi * settings(k).radius ** 2), [32, 4800], "band", 1)
            emit[k + ".gas"] = gas
        else:
            traces = [solve(e, memory=memory) for e in hits]
            j, y, _ = bronze.simulate(c, k, [(e, a[:, 0]) for e, a in zip(hits, traces)], duration)
            add(k, j, y)
        for e, a in zip(hits, traces):
            records[id(e)] = a
            j = floor(R * e["t"])
            force = attack(a[:, 0], R * e["t"] - j) / R
            if k in drums:
                add(k + ".tip", j - 32, contact_tone(e, force))
            else:
                add(k, j - 32, stick(e, force))
    # External pressure contribution at the snare.
    bleed = np.zeros(count)
    for k in groups:
        if k == "snare":
            continue
        distance = np.linalg.norm(xyz(k) - xyz("snare"))
        shift = round(distance * R / 343.2)
        bleed[shift:] += emit[k][:-shift] / distance
    skin = np.zeros(count)
    for freq, gain in [(194, 1.0), (322, 0.63), (419, 0.35), (564, 0.26)]:
        b, a = s.iirpeak(freq, 14.0, fs=R)
        skin += gain * s.lfilter(b, a, bleed)
    origin = max(0, floor(events[0]["t"] * R) - 32)
    unloaded = snare_displacement if "snare" in groups else np.zeros(count)
    dry = wires(unloaded, origin) if "snare" in groups else np.zeros(count)
    coupled = wires(unloaded + skin * 0.00032, origin) if np.any(skin) else dry
    emit["snare.wires"] = -coupled
    return emit, [(e, records[id(e)]) for e in events], taps, coupled - dry


def dry_mix(emit):
    out = np.zeros((len(next(iter(emit.values()))), 2))
    for name, y in emit.items():
        k, _, face = name.partition(".")
        gain = {"bottom": -0.45, "shell": 0.66, "vent": 0.54, "gas": 0.0, "wires": -1.0}.get(face, 1.0)
        pan = xyz(k)[0] * 0.8
        out += gain * y[:, None] * np.sqrt(0.5 * np.array([1 - pan, 1 + pan]))
    return filt(out.T, 19800, "low", 5).T.copy()


def play(events, duration, stems=False, taps=None, treatment=Treatment()):
    emit, records, pressure, buzz = sources(events, duration, treatment)
    if taps is not None:
        taps.update(pressure)
    direct = dry_mix(emit)
    if not stems:
        return direct, records
    from stage import record, submixes

    return direct, records, submixes(record(emit))["Overheads"], buzz
