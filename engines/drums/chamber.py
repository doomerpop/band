"""Mass-normalized two-membrane / cylindrical acoustic cavity eigenproblem.

Inward-positive displacement q on each head. The pressure variable p has
energy ||p||²/2. For each angular order p=Bq-Omega*u, where u describes
fluid motion. The uniform compression term in B has no fluid oscillator.
The resulting stiffness is diag(W²,0) + [B,-Omega].T @ [B,-Omega].
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import pi, sqrt
import numpy as np
from scipy import special as sp
from scipy.linalg import eigh
from scipy.optimize import brentq
from layout import drums

AIR = 1.204
C = 343.2
NR = 10
NA = 6
NZ = 10


@dataclass(frozen=True)
class Spec:
    name: str
    radius: float
    depth: float
    tensions: tuple
    densities: tuple

    @property
    def volume(self):
        return pi * self.radius**2 * self.depth


@dataclass
class Modes:
    freq: np.ndarray
    m: np.ndarray
    loss: np.ndarray
    top: np.ndarray
    bottom: np.ndarray
    pressure: np.ndarray
    radial: np.ndarray
    feed: np.ndarray
    matrix: np.ndarray | None = None

    def surface(self, r, lower=False, width=0.0):
        shape = sp.jv(self.m[:, None], self.radial * r)
        if width:
            shape *= np.exp(-0.25 * (self.radial * width) ** 2)
        return np.sum(shape * (self.bottom if lower else self.top), axis=1)


@lru_cache(None)
def transverse(m, nr, na):
    # Orthonormal radial factors in 2*r*dr on the unit disk.
    alpha = sp.jn_zeros(m, nr)
    beta = sp.jnp_zeros(m, na) if m else np.r_[0.0, sp.jnp_zeros(0, na - 1)]
    norm = np.abs(sp.jv(m + 1, alpha))
    anorm = np.abs(sp.jv(m, beta)) * np.sqrt(1 - (m / np.maximum(beta, 1.0e-10)) ** 2)
    # Green's identity gives the overlap of Dirichlet membrane and Neumann air modes.
    overlap = 2 * alpha[:, None] * sp.jv(m + 1, alpha)[:, None] * sp.jv(m, beta)[None, :]
    overlap /= (alpha[:, None] ** 2 - beta[None, :] ** 2) * norm[:, None] * anorm[None, :]
    return alpha, beta, norm, anorm, overlap


def boundary(spec, m, nr=NR, na=NA, nz=NZ):
    R, L = spec.radius, spec.depth
    alpha, beta, norm, anorm, overlap = transverse(m, nr, na)
    k = alpha / R
    # Approximate exterior radiation mass only. The internal gas is explicit.
    density = np.asarray(spec.densities)[:, None] + 1.12 * AIR / k
    w2 = (np.asarray(spec.tensions)[:, None] * k * k * (1 + 2.0e-5 * alpha**2) / density).ravel()
    axial = np.arange(nz)
    omega = C * np.hypot(beta[:, None] / R, pi * axial[None, :] / L).ravel()
    end = np.sqrt(1.0 + (axial > 0))
    B = C * sqrt(AIR / L) * overlap[:, :, None] * end
    both = np.vstack([B.reshape(nr, -1), (B * (-1.0) ** axial).reshape(nr, -1)])
    both /= np.sqrt(density.ravel())[:, None]
    # Exclude the null coordinate without discarding uniform compression.
    keep = omega > 0
    field = np.column_stack((both.T, -np.diag(omega)[:, keep]))
    return alpha, beta, norm, anorm, density, w2, omega, field


def block(spec, m, nr=NR, na=NA, nz=NZ):
    R, L = spec.radius, spec.depth
    alpha, beta, norm, anorm, density, w2, omega, field = boundary(spec, m, nr, na, nz)
    keep = omega > 0
    axial = np.arange(nz)
    end = np.sqrt(1.0 + (axial > 0))
    K = field.T @ field
    K[np.diag_indices(2 * nr)] += w2
    vals, U = eigh(K, driver="evd", check_finite=False)
    if not vals[0] > 0:
        raise ValueError("nonpositive stiffness")
    w = np.sqrt(vals)
    f = w / (2 * pi)
    factor = sqrt((2 if m else 1) / (pi * R * R))
    top = U[:nr].T * factor / (norm * np.sqrt(density[0]))
    bottom = U[nr : 2 * nr].T * factor / (norm * np.sqrt(density[1]))
    # Virtual pressure tap at 0.31 R, 0.27 L in SI (per unit modal displacement).
    psi = (sp.jv(m, beta * 0.31) / anorm)[:, None] * end * np.cos(axial * pi * 0.27)
    pressure = C * sqrt(AIR / L) * factor * psi.ravel() @ field @ U
    membrane_loss = (6.91 / drums[spec.name][-1]) * (1 + 0.16 * (m > 0) + 0.00078 * alpha**2)
    losses = np.r_[membrane_loss, membrane_loss * 1.11, 9.0 + 0.006 * omega[keep] / (2 * pi)]
    loss = (U**2).T @ losses + 0.008 * f
    # Retain the modes carrying the long waves of the struck skin for contact.
    feed = (U[:nr][alpha < 11.9] ** 2).sum(axis=0) > 0.003
    return Modes(
        f, np.full(len(f), m), loss, top, bottom, pressure, np.tile(alpha, (len(f), 1)), feed, K
    )


@lru_cache(None)
def settings(k):
    diam, depth, _, _, f0, rho, _ = drums[k]
    R = diam * 0.0127 - (0.003 if k == "snare" else 0.006)
    bottom_density = {"kick": 0.37, "snare": 0.116}.get(k, 0.325)
    ratio = {"kick": 1.16, "snare": 1.52, "rack": 1.17, "floor": 1.13, "low": 1.1}[k]
    extra = 1.12 * AIR * R / 2.40482556
    rel = ratio**2 * (bottom_density + extra) / (rho + extra)

    def spec(T):
        return Spec(k, R, depth * 0.0254, (T, T * rel), (rho, bottom_density))

    T = brentq(lambda t: block(spec(t), 0).freq[0] - f0, 1, 30000, xtol=1.0e-8)
    return spec(T)


@lru_cache(16)
def chamber(k, depth_scale=1.0):
    spec = settings(k)
    if depth_scale <= 0:
        raise ValueError("invalid shell depth")
    spec = replace(spec, depth=spec.depth * depth_scale)
    blocks = [block(spec, m) for m in range(16)]
    return Modes(
        *(
            np.concatenate([getattr(b, name) for b in blocks])
            for name in ("freq", "m", "loss", "top", "bottom", "pressure", "radial", "feed")
        )
    )


@lru_cache(16)
def contact_basis(k, depth_scale=1.0):
    a = chamber(k, depth_scale)
    # The contact projection can be smaller than the radiating basis.
    keep = a.feed & (a.freq < 17000)
    return Modes(
        *(
            getattr(a, name)[keep]
            for name in ("freq", "m", "loss", "top", "bottom", "pressure", "radial", "feed")
        )
    )
