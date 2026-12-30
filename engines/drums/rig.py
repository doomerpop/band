"""Shared stage plot in metres. +Y faces the audience, +X is drummer's right."""

from dataclasses import dataclass
from math import cos, sin, sqrt
from layout import drums, plates


@dataclass(frozen=True)
class Mic:
    point: tuple
    aim: tuple
    pattern: float
    model: str
    focus: str
    pan: float = 0.0
    polarity: int = 1
    clip: tuple | None = None


def pos(k, u=0.0, v=0.0, h=0.0):
    if k in drums:
        _, _, (x, y, z), a, *_ = drums[k]
    else:
        _, (x, y, z), a, *_ = plates[k]
    return x + u, y + v * cos(a) - h * sin(a), z + v * sin(a) + h * cos(a)


def opening(k):
    if k == "kick":
        return pos(k, 0.124, -0.067, -0.4572)
    angle = vent_angle(k)
    r = drums[k][0] * 0.0127
    return pos(k, r * cos(angle), r * sin(angle), -drums[k][1] * 0.0254 * 0.72)


def vent_angle(k):
    return dict(snare=0.62, rack=1.07, floor=0.83, low=2.28)[k]


def location(k):
    angle = dict(snare=1.885, rack=3.08, floor=0.21, low=0.20)[k]
    return cos(angle), sin(angle)


def plot():
    table = {}
    r = 0.2734
    table["Kick In"] = Mic(
        pos("kick", r * 0.31 * cos(0.32), r * 0.31 * sin(0.32), -0.27 * 0.4572),
        pos("kick", 0.01, 0, 0),
        0.5,
        "boundary",
        "kick",
    )
    table["Kick Out"] = Mic(
        pos("kick", -0.078, 0.024, -0.552), pos("kick", -0.048, 0.016, -0.4572), 0.38, "large", "kick"
    )
    for k, name, pan in [
        ("snare", "Snare Top", 0.0),
        ("rack", "Rack", -0.25),
        ("floor", "Floor 14", 0.34),
        ("low", "Floor 16", 0.56),
    ]:
        r = drums[k][0] * 0.0127
        dx, dy = location(k)
        table[name] = Mic(
            pos(k, (r - 0.024) * dx, (r - 0.024) * dy, 0.055),
            pos(k, 0.041 * dx, 0.041 * dy),
            0.55,
            "dynamic",
            k,
            pan,
            1,
            pos(k, (r + 0.0125) * dx, (r + 0.0125) * dy, 0.012),
        )
    h = -drums["snare"][1] * 0.0254
    table["Snare Bottom"] = Mic(
        pos("snare", -0.092, 0.054, h - 0.068),
        pos("snare", -0.01, 0, h),
        0.5,
        "pencil",
        "snare",
        0.0,
        -1,
        pos("snare", -0.162, 0.103, h - 0.012),
    )
    table["Hat"] = Mic(
        pos("hat", -0.114, 0.045, 0.137), pos("hat", -0.103, 0.034, 0.018), 0.5, "pencil", "hat", -0.56
    )
    snare = pos("snare")
    for sign, label in [(-1, "L"), (1, "R")]:
        x = 0.075 + 0.508 * sign
        y = -0.062
        z = snare[2] + sqrt(1.37**2 - (x - snare[0]) ** 2 - (y - snare[1]) ** 2)
        table["OH " + label] = Mic(
            (x, y, z), (0.09 + sign * 0.405, 0.06, 0.77), 0.5, "overhead", "overhead", sign
        )
        table["Room " + label] = Mic(
            (sign * 1.88, 3.26, 1.523), (0.06, 0.15, 0.78), 0.24, "room", "room", sign
        )
    return table


MICS = plot()
