"""Stage kit. Add wall bending, an air slug, head losses and stretching to the cavity."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import pi, sqrt
from typing import NamedTuple
import numpy as np
from scipy.linalg import eigh
from scipy.special import jv
from chamber import boundary, settings, AIR, C, NR, NZ, NA
from layout import drums, port_radius


@dataclass(frozen=True)
class Treatment:
    shell: bool = True
    vent: bool = True
    felt: bool = True
    stretch: bool = True


class Bank(NamedTuple):
    freq: np.ndarray
    m: np.ndarray
    loss: np.ndarray
    top: np.ndarray
    bottom: np.ndarray
    radial: np.ndarray
    pressure: np.ndarray
    shell: np.ndarray
    air: np.ndarray
    tension: np.ndarray

    def read(self, r, width=0.0, bottom=False):
        w = jv(self.m[:, None], self.radial * r) * np.exp(-0.25 * (self.radial * width) ** 2)
        return np.sum((self.bottom if bottom else self.top) * w, axis=1)


def vent(spec):
    radius = port_radius(spec.name)
    length = (0.002 if spec.name == "kick" else 0.009) + 1.7 * radius
    return pi * radius**2, length


def section(spec, m, treatment):
    R, L = spec.radius, spec.depth
    alpha, beta, norm, anorm, density, w2, omega, F = boundary(spec, m)
    brass = spec.name == "snare"
    # Effective hoop stiffness and distributed fittings. Two axial shapes
    # per angular order. A rigid displacement of the complete kit is excluded.
    h, rho, E, nu = (0.003, 8460, 100e9, 0.34) if brass else (0.006, 655, 8.8e9, 0.31)
    mu = rho * h + (0.94 if brass else 0.68) / (2 * pi * R * L)
    factor = sqrt((2 if m else 1) / (pi * R * R))
    j = np.arange(NZ)
    end = np.sqrt(1.0 + (j > 0))
    gas_omega = omega[omega > 0]
    losses = (6.91 / drums[spec.name][-1]) * (1 + 0.16 * (m > 0) + 0.00078 * alpha**2)
    rates = np.r_[losses, losses * 1.11, 9.0 + 0.006 * gas_omega / (2 * pi)]
    stiff = np.r_[w2, np.zeros(len(gas_omega))]
    shell_start = F.shape[1]
    modes = []
    socket = []
    if treatment.shell:
        for a in range(3):
            if a == 0 and m == 1:
                continue
            l = a * pi / L
            radial = (m / R) ** 2 + l * l
            # Membrane breathing and circumferential bending of a thin
            # cylindrical wall. Free rings include in-plane inertia.
            hoop = (1 if m == 0 else (l * l / radial) ** 2) / R**2
            bend = h * h / (12 * (1 - nu**2)) * (radial - 1 / R**2) ** 2
            inertia = mu * (1 + 1 / (m * m) if m >= 2 and not a else 1)
            stiffness = E * h * (hoop + bend) / inertia
            if m > 1:
                stiffness += (2 * pi * (95 if brass else 64)) ** 2
            shell_mass = 2 * pi * R * L * inertia / (2 if m else 1)
            # Surface integral of the orthonormal pressure functions
            # against the wall's normal displacement.
            overlap = jv(m, beta) / anorm
            w = C * sqrt(AIR) * factor * 2 * pi * R * sqrt(L) / ((2 if m else 1) * sqrt(shell_mass))
            column = np.zeros((NA, NZ))
            column[:, a] = w * overlap
            F = np.column_stack((F, column.ravel()))
            stiff = np.r_[stiff, stiffness]
            rates = np.r_[rates, 10 + sqrt(stiffness) * (0.0026 if brass else 0.007)]
            modes.append(end[a] * np.cos(a * pi * 0.42) / sqrt(shell_mass))
            socket.append(end[a] * np.array([1, (-1) ** a]) / sqrt(shell_mass))
    opened = treatment.vent and m == 0
    area, neck = vent(spec)
    if opened:
        # Uniform pressure is the driving variable of the low-frequency
        # air slug. Positive velocity points out. End mass is included once.
        column = np.zeros(len(F))
        column[0] = -C * sqrt(area / (spec.volume * neck))
        F = np.column_stack((F, column))
        stiff = np.r_[stiff, 0.0]
        rates = np.r_[rates, 3.5 if spec.name == "kick" else 10.0]
    K = F.T @ F + np.diag(stiff)
    if modes:
        # A compliant bearing edge ties the two membranes to the shell.
        # Squared extension gives a symmetric positive stiffness contribution.
        for side in range(2):
            u = np.zeros(len(K))
            u[side * NR : (side + 1) * NR] = (
                0.16 * factor * jv(m, alpha * 0.92) / (norm * np.sqrt(density[side]))
            )
            u[shell_start : shell_start + len(modes)] = -np.array(socket)[:, side]
            K += (42000 if brass else 18000) * np.outer(u, u)
    eig, U = eigh(K, driver="evd", check_finite=False)
    if not eig[0] > 0:
        raise ValueError("unstable drum")
    freq = np.sqrt(eig) / (2 * pi)
    participation = U[:NR] ** 2
    motion = participation[alpha < 13.5].sum(axis=0)
    shell_energy = (U[shell_start : shell_start + len(modes)] ** 2).sum(axis=0)
    keep = ((motion > 0.004) | (shell_energy > 0.08) | ((m == 0) & (freq < 550))) & (freq < 16000)
    if opened:
        keep |= U[-1] ** 2 > 0.01
    freq = freq[keep]
    U = U[:, keep]
    B = U[:NR].T * factor / (norm * np.sqrt(density[0]))
    D = U[NR : 2 * NR].T * factor / (norm * np.sqrt(density[1]))
    psi = (jv(m, beta * 0.31) / anorm)[:, None] * end * np.cos(j * pi * 0.27)
    pressure = C * sqrt(AIR / L) * factor * psi.ravel() @ F @ U
    shell = np.asarray(modes) @ U[shell_start : shell_start + len(modes)]
    air = U[-1] / sqrt(AIR * area * neck) if opened else np.zeros(len(freq))
    rates = (U**2).T @ rates + 0.008 * freq
    if treatment.felt:
        # Porous treatment at the lower wall. Estimate loss from the
        # fraction of modal energy in the cavity and in the two heads.
        fraction = (U[2 * NR : shell_start] ** 2).sum(axis=0)
        coverage = dict(kick=0.22, snare=0.008, rack=0.019, floor=0.029, low=0.033)[spec.name]
        rates += coverage * (21 + fraction * (41 + 0.008 * freq))
    tension = w2[:NR] @ (U[:NR] ** 2)
    return Bank(
        freq,
        np.full(len(freq), m),
        rates,
        B,
        D,
        np.tile(alpha, (len(freq), 1)),
        pressure,
        shell,
        air,
        tension,
    )


@lru_cache(48)
def bank(k, scale=1.0, treatment=Treatment()):
    s = settings(k)
    if scale <= 0:
        raise ValueError("depth scale")
    parts = [section(replace(s, depth=s.depth * scale), m, treatment) for m in range(16)]
    return Bank(*(np.concatenate(x) for x in zip(*parts)))


def evolve(lib, events, seconds, rate=192000, treatment=Treatment(), listen=True):
    """One continuous state per drum, including motion between the strikes."""
    import ctypes as ct

    k = events[0]["name"]
    base = events[0]["t"]
    scale = events[0].get("depth_scale", 1.0)
    if any(e["name"] != k or e.get("depth_scale", 1.0) != scale for e in events):
        raise ValueError("One shell at a fixed depth per integration")
    plate = bank(k, scale, treatment)
    spec = settings(k)
    idx = np.r_[np.arange(len(plate.m)), np.flatnonzero(plate.m)]
    m = plate.m[idx]
    phase = np.zeros(len(m))
    phase[len(plate.m) :] = -pi / 2
    omega = 2 * pi * plate.freq[idx]

    def pick(vector, angle):
        return vector[idx] * np.cos(m * angle + phase)

    # Coordinates point into the drum. Emit physical outward velocities.
    dims = spec.radius
    top = -pick(plate.read(0.35, 0.135), 0.32)
    bottom = -pick(plate.read(0.24, 0.135, True), 0.32)
    wire = -pick(plate.read(0.12, 0.18, True), 0.0)
    gas = pick(plate.pressure, 0.32)
    wall = -pick(plate.shell, -0.85)
    air = plate.air[idx]
    felt = pick(plate.read(0.74 if k == "kick" else 0.89, 0.14 if k == "kick" else 0.062), -pi / 2)
    loss = plate.loss[idx]
    w = omega / rate
    decay = np.exp(-loss / rate)
    # Positive quartic potential gamma/4 * (q^T S q)^2.
    # S retains the diagonal batter stiffness fractions in the coupled basis.
    stretch = plate.tension[idx]
    coeff = np.stack(
        [
            decay * np.cos(w),
            decay * np.sin(w) / omega,
            decay * np.sin(w) * omega,
            stretch,
            air,
            felt,
            top,
            bottom,
            gas,
            wall,
            wire,
        ]
    )
    starts = np.array([round((e["t"] - base) * rate) for e in events], np.int32)
    speeds = np.array([e["v"] for e in events], float)
    drive = np.stack(
        [pick(plate.read(e["r"], (0.013 if k == "kick" else 0.0038) / dims), e["theta"]) for e in events]
    )
    span = round(rate * (0.023 if k == "kick" else 0.014))
    if np.any(np.diff(starts) < span):
        raise ValueError("overlapping contact on " + k)
    frames = max(round(seconds * rate), int(starts[-1]) + span)
    trace = np.zeros((len(events), span, 6))
    output = np.zeros((frames, 7)) if listen else None
    energy = np.zeros(2)
    striker = (0.082, 2.7e6, 1.48, 0.115) if k == "kick" else (0.023, 2.1e7, 1.5, 0.073)
    gamma = dict(kick=0.56, snare=0.58, rack=0.94, floor=1.05, low=1.1)[k] if treatment.stretch else 0.0
    pad = dict(kick=1.85, snare=0.045, rack=0.075, floor=0.134, low=0.2)[k] if treatment.felt else 0.0
    area, neck = vent(spec)
    pars = np.array([*striker, gamma, 1.24 / (2 * neck), pad, air @ felt])
    A = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    I = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.drum.argtypes = [ct.c_int] * 4 + [ct.c_double, A, A, I, A, A, A, ct.c_void_p, A]
    lib.drum.restype = None
    lib.drum(
        len(idx),
        frames,
        len(events),
        span,
        1 / rate,
        pars,
        coeff,
        starts,
        speeds,
        drive,
        trace,
        output.ctypes.data if listen else None,
        energy,
    )
    if not np.isfinite(trace).all() or (listen and not np.isfinite(output).all()):
        raise ValueError(k)
    return trace, output, energy
