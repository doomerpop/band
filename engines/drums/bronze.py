"""Flexural vibration on an annulus, with a stiff bell and free outer rim.

Radial cubic Hermite elements and Fourier angle functions. Radial slopes
are stored scaled by element length. The clamped collar is 12 mm across.
"""

from math import pi, sqrt
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from layout import plates

E, RHO, NU = 109e9, 8710.0, 0.34
COLLAR = 0.006
MAXF = 19400.0
RATE = 96000


def basis(u):
    return np.array([1 - 3 * u * u + 2 * u**3, u - 2 * u * u + u**3, 3 * u * u - 2 * u**3, u**3 - u * u])


@dataclass
class Plate:
    radius: float
    hz: np.ndarray
    shape: np.ndarray
    order: np.ndarray
    angle: np.ndarray
    rigidity: float

    def project(self, radius, theta, width=0.003):
        grid = self.shape.shape[1] // 2 - 1
        loc = np.clip((radius * self.radius - COLLAR) / (self.radius - COLLAR), 0, 1) * grid
        j = min(int(loc), grid - 1)
        radial = self.shape[:, 2 * j : 2 * j + 4] @ basis(loc - j)
        angular = np.cos(self.order * theta + self.angle)
        return radial * angular * np.exp(-0.25 * width**2 * 2 * pi * self.hz / self.rigidity)


@lru_cache(16)
def spectrum(k, grid=36, lower=False):
    diam, _, _, _, h, _ = plates[k]
    if lower:
        h *= 1.19
    radius = diam * 0.0127
    dx = (radius - COLLAR) / grid
    cB = h * sqrt(E / (12 * RHO * (1 - NU**2)))
    # Work in r and angle. Each local energy has powers 0, 2 and 4 of m.
    nodes = COLLAR + dx * np.arange(grid)
    mass, k0, k2, k4 = np.zeros((4, grid, 4, 4))
    points, weights = np.polynomial.legendre.leggauss(5)
    for u, w in zip((points + 1) / 2, weights / 2):
        r = nodes + dx * u
        s = r / radius
        t = h * (1.18 - 0.37 * s + 0.76 * np.exp(-((s / 0.24) ** 4)))
        if k == "dark":
            t *= 1.13 - 0.22 * s
        if k == "ride":
            t *= 1 + 0.33 * np.exp(-((s / 0.255) ** 6))
        if k == "crash":
            t *= 0.97 + 0.06 * s
        if k == "china":
            t *= 1 + 0.24 * np.exp(-(((s - 0.74) / 0.05) ** 2))
        area = w * dx * r
        dm = RHO * t * area
        D = area * E * t**3 / (12 * (1 - NU**2))
        N = basis(u)
        dr = (
            np.array([6 * u * u - 6 * u, 3 * u * u - 4 * u + 1, 6 * u - 6 * u * u, 3 * u * u - 2 * u])
            / dx
        )
        drr = np.array([12 * u - 6, 6 * u - 4, 6 - 12 * u, 6 * u - 2]) / dx**2
        A = dr / r[:, None]
        B = N / r[:, None] ** 2

        def outer(x, y):
            return x[..., :, None] * y[..., None, :]

        # In polar coordinates curvature components are N'', A-m²B, m(A-B).
        mass += dm[:, None, None] * outer(N, N)
        k0 += D[:, None, None] * (outer(drr, drr) + outer(A, A) + NU * (outer(drr, A) + outer(A, drr)))
        k2 += D[:, None, None] * (
            -outer(A, B)
            - outer(B, A)
            - NU * (outer(drr, B) + outer(B, drr))
            + 2 * (1 - NU) * outer(A - B, A - B)
        )
        k4 += D[:, None, None] * outer(B, B)
        # Effective restoring force for the curved profile, strongest at bell and flange.
        shell = (
            48 + 92 * (20 / diam) * np.exp(-(s**2) / 0.72) + 570 * np.exp(-(((s - 0.19) / 0.115) ** 2))
        )
        if k == "china":
            shell += 250 * np.exp(-(((s - 0.78) / 0.075) ** 2))
        k0 += (dm * (2 * pi * shell) ** 2)[:, None, None] * outer(N, N)

    def assemble(elements):
        a = np.zeros((2 * grid + 2, 2 * grid + 2))
        for j, b in enumerate(elements):
            a[2 * j : 2 * j + 4, 2 * j : 2 * j + 4] += b
        return a[2:, 2:]

    M, K, P, Q = map(assemble, (mass, k0, k2, k4))
    modes = []
    for m in range(96):
        lam, U = eigh(K + m * m * P + m**4 * Q, M, check_finite=False, driver="gvd")
        if lam[0] > (MAXF * 2 * pi) ** 2:
            break
        for j in np.flatnonzero(lam < (MAXF * 2 * pi) ** 2):
            f = sqrt(lam[j]) / (2 * pi)
            phi = np.r_[0.0, 0.0, U[:, j]] / sqrt(pi if m else 2 * pi)
            # Deterministic, slight departure from rotational symmetry.
            seed = 771 + 1031 * list(plates).index(k) + 101 * m + int(j) + int(lower) * 100009
            rng = np.random.default_rng(seed)
            phase = rng.uniform(-pi, pi) if m else 0.0
            split = rng.uniform(0.001, 0.009) if m else 0.0
            modes.append((f * (1 - split), phi, m, phase))
            if m and f * (1 + split) < MAXF:
                modes.append((f * (1 + split), phi, m, phase + pi / 2))
    f, U, m, a = map(np.asarray, zip(*sorted(modes, key=lambda q: q[0])))
    return Plate(radius, f, U, m, a, cB)


from scipy import signal
import ctypes as ct


def simulate(lib, k, hits, duration, strength=None, points=192, offset=0.0):
    """Drive one shared radiator with a sequence of (event, force in N) pairs."""
    A = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    I = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.flex.argtypes = [ct.c_int] * 7 + [ct.c_double, I] + [A] * 7
    lib.flex.restype = None
    p = spectrum(k)
    pair = k == "hat"
    if pair:
        other = spectrum(k, lower=True)
    f = np.r_[p.hz, other.hz] if pair else p.hz
    n = len(f)
    start = max(0, int(hits[0][0]["t"] * 48000) - 80)
    stop = min(
        int(round(duration * 48000)),
        round((hits[-1][0]["t"] + plates[k][-1] * 1.25 + (0.5 if not pair else 2.2)) * 48000),
    )
    if pair and hits[-1][0].get("open", 0.0) == 0.0:
        stop = min(stop, round((hits[-1][0]["t"] + 0.26) * 48000))
    steps = 2 * (stop - start)
    gap = np.zeros(steps)
    loads = []
    drives = []
    times = []
    prior = 0.0
    for e, force in hits:
        t = e["t"] * RATE - 2 * start
        j = int(np.floor(t))
        frac = t - j
        x = np.arange(-96, 97) / 2 - frac
        kernel = np.sinc(0.85 * x) * np.kaiser(len(x), 10.0)
        loads.append(signal.fftconvolve(force, kernel / kernel.sum())[::2] / RATE)
        times.append(j - 48)
        drive = p.project(e["r"], e["theta"])
        # Reduced impedance radiates a fraction of the striker energy.
        drive *= dict(hat=0.245, ride=0.425, crash=0.227, dark=0.224, splash=0.19, china=0.221)[k]
        if pair:
            drive = np.r_[drive, np.zeros(len(other.hz))]
            now = 0.012 * e.get("open", 0.0)
            a, b = max(0, j - round(0.057 * RATE)), max(0, j - round(0.008 * RATE))
            gap[a:b] = np.linspace(prior, now, b - a)
            gap[b:] = now
            prior = now
        drives.append(drive)
    az = 0
    if pair:
        if points < 1:
            raise ValueError("rim quadrature must be positive")
        m = np.r_[p.order, other.order]
        az = 2 * (int(m.max()) + 1)
        a = np.arange(points) * (2 * pi / points) + offset
        table = np.arange(az // 2)[:, None] * a
        cs = np.stack((np.cos(table), np.sin(table)), axis=1).ravel()

        def rim(q):
            radial = Plate(q.radius, q.hz, q.shape, q.order, np.zeros_like(q.angle), q.rigidity)
            g = radial.project(0.976, 0, 0.013)
            return np.stack((g * np.cos(q.angle), -g * np.sin(q.angle)))

        bc, bs = np.concatenate([rim(p), -rim(other)], axis=1)
        patches = np.r_[bc, bs, 1 / (2 * pi * f), 2 * m, cs]
    else:
        points = 0
        patches = np.zeros(4 * n)

    # Two close pressure observations. A plate radiates weakly below
    # coincidence, then the mic and air progressively lose high frequencies.
    def read(q):
        return 0.66 * q.project(0.46, -1.34, 0.001) + 0.48 * q.project(0.857, 0.27, 0.001)

    raw = np.r_[read(p), read(other) * 0.84] if pair else read(p)
    low = dict(hat=2880, ride=1400, crash=1300, dark=1090, splash=1600, china=1100)[k]
    mic = raw * (f / low) ** 1.85 / (1 + (f / low) ** 1.85) * np.exp(-((f / 17800) ** 4))
    mic *= (f / 1800) ** dict(hat=1.58, ride=1.04, dark=0.95, crash=1.29, china=0.81, splash=1.44)[k]
    tau = 1.5 if pair else plates[k][-1]
    loss = 6.91 / tau * (0.61 + (f / 8000) ** 1.24)
    if k == "ride":
        mic *= 0.79 + 0.53 * np.exp(-(((f - 2580) / 1450) ** 2))
        loss += np.maximum(0, 1 - f / 2600) * 2.25
    if k == "china":
        mic *= 1 + 0.75 * np.exp(-(((f - 1100) / 520) ** 2))
    if k == "hat":
        loss += 7.0 + f * 0.00062
    strain = raw * np.exp(-((f / 1950) ** 2))
    strain /= np.linalg.norm(strain)
    damp = np.exp(-loss / RATE)
    coeff = np.array(
        [
            damp * np.cos(2 * pi * f / RATE),
            damp * np.sin(2 * pi * f / RATE),
            mic,
            strain,
            (35 + f * 0.003) / RATE,
        ]
    )
    if strength is None:
        strength = dict(hat=3.1, ride=0.78, crash=3.5, dark=2.5, splash=2.32, china=5.8)[k]
    output = np.empty(steps)
    stats = np.zeros(4 + (steps + 95) // 96)
    lib.flex(
        steps,
        n,
        len(hits),
        len(loads[0]),
        points,
        len(p.hz),
        az,
        strength,
        np.array(times, "i"),
        np.array(loads),
        np.array(drives),
        coeff,
        np.array(patches, dtype=float),
        gap,
        output,
        stats,
    )
    y = signal.resample_poly(output, 1, 2, window=("kaiser", 11.0))
    y *= dict(hat=1.7, ride=1.01, crash=0.705, dark=1.08, splash=0.33, china=1.02)[k]
    return start, y, stats
