"""Metres, right handed. Centres refer to the playing head or the cymbal edge plane."""

from math import acos, atan2, cos, dist, exp, hypot, pi, sin

# diameter, depth, centre, rotation X, fundamental, effective areal mass, T60
drums = {
    "kick": (22, 18, (0.145, 0.18, 0.314), pi / 2, 53, 0.59, 0.34),
    "snare": (14, 6.5, (-0.117, -0.142, 0.71), 0.048, 194, 0.36, 0.29),
    "rack": (10, 7, (-0.116, 0.256, 0.861), 0.205, 147, 0.42, 0.77),
    "floor": (14, 14, (0.52, -0.068, 0.68), 0.035, 98, 0.45, 0.8),
    "low": (16, 16, (0.558, -0.522, 0.655), 0.024, 73.4, 0.48, 0.91),
}
# diameter, centre, tilt X, stand XY, metal thickness, effective decay
plates = {
    "hat": (15, (-0.49, -0.104, 0.906), 0, (-0.49, -0.104), 0.00124, 0.15),
    "dark": (20, (-0.473, 0.32, 1.092), 0.156, (-0.56, 0.407), 0.00125, 2.85),
    "splash": (10, (-0.105, 0.466, 1.106), 0.18, (-0.307, 0.555), 0.00087, 1.14),
    "ride": (22, (0.268, 0.336, 0.994), 0.197, (0.514, 0.417), 0.0022, 3.9),
    "crash": (20, (0.575, 0.099, 1.226), 0.21, (0.829, 0.161), 0.00135, 3.2),
    "china": (20, (0.804, -0.307, 1.043), 0.04, (0.914, -0.33), 0.00115, 1.85),
}


def height(k, r):
    bell = 0.026 if k == "splash" else 0.048
    return (
        bell * (1 - r**1.6) * 0.57
        + bell * 0.5 * exp(-((r / 0.212) ** 4))
        + (0.048 * max(0, (r - 0.71) / 0.29) ** 1.7 if k == "china" else 0)
    )


def target(e):
    k = e["name"]
    spec = drums.get(k) or plates[k]
    (x, y, z), a = spec[2:4] if k in drums else spec[1:3]
    r = e["r"]
    m = r * spec[0] * 0.0127
    u = m * cos(e["theta"])
    v = m * sin(e["theta"])
    w = 0 if k in drums else height(k, r) + (0.012 * e.get("open", 0) if k == "hat" else 0)
    return (x + u, y + v * cos(a) - w * sin(a), z + v * sin(a) + w * cos(a))


# Transmission geometry. Tip face lies 20.35 mm in front of the striking head centre.
axle = 0.101
arm = hypot(0.159 - axle, 0.213)
contact_angle = -atan2(0.159 - axle, 0.213)


# Rigid link joins a 22 mm eccentric and longboard clevis. Lower circle intersection.
def cam_point(angle):
    a = angle - 0.56
    return 0.022 * cos(a) - 0.004 * sin(a), 0.101 + 0.022 * sin(a) + 0.004 * cos(a)


def toe(angle):
    return -0.288 + 0.259 * cos(angle), 0.018 + 0.259 * sin(angle)


link_length = dist(cam_point(0.56), toe(0.202))


def board(angle):
    y, z = cam_point(angle)
    x = y + 0.288
    h = z - 0.018
    c = (0.259**2 + x * x + h * h - link_length**2) / (0.518 * hypot(x, h))
    return atan2(h, x) - acos(c)


def lever(pedal):
    lo, hi = -0.42, 0.6
    if not board(lo) <= pedal <= board(hi):
        raise ValueError("pedal outside working range")
    for _ in range(45):
        a = (lo + hi) / 2
        if board(a) < pedal:
            lo = a
        else:
            hi = a
    return a


def port_radius(k):
    # Kick front ring and side grommets, in metres.
    return 0.0508 if k == "kick" else (0.005 if k == "snare" else 0.0045)
