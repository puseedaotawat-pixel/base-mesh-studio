"""The realistic bases (the styles with "human": true): a grown person's body and head out of the smooth bases.

    python realistic.py [woman] [man]     writes mesh_semi_realistic*.json and styles/semi_realistic*.json

The bodies are given: bodies/life_<kind>.glb, measured by life.py. No picture is used. The corners of the
smooth bases are brought to those measures and laid onto the skin, so that every organ is a part of its own.
The head has the body's skull, jaw and ears; the front of the face, which the bodies only hint at, is a
shell with a real face's sockets, nose and lips (`MAN`, `WOMAN`). A head's units: from the irises to the chin = 1; x out from the middle, y down from the
irises, z ahead of the ear. Corners are numbered as in the bases' heads.
"""
import json
import sys
from functools import lru_cache

import numpy as np

import character
import life
from join import crossings


def half(name):
    """(its file, its mesh) of a smooth base: the half with x >= 0"""
    d = json.loads((character.HERE / f'mesh_{name}.json').read_text('utf8'))
    return d, d['mesh']


def head_of(name):
    """(corners in the head's units, faces) of a smooth base's head"""
    d, m = half(name)
    iris, chin = d['points']['iris']['left'][1], d['points']['chin']['middle'][1]
    faces = [f for f, q in zip(m['faces'], m['parts']) if q == 'head']
    ids = sorted({i for f in faces for i in f})
    at = {i: k for k, i in enumerate(ids)}
    p = np.array(m['points'])[ids]
    u = chin - iris
    return np.stack([p[:, 0] / u, (p[:, 1] - iris) / u, p[:, 2] / u + .18], 1), [[at[i] for i in f] for f in faces]


OLD, FACES = head_of('anime_semi_realistic_man')


def pchip(xs, ys):
    """The smooth curve through the points, without a bump between them."""
    x, y = (np.array(xs, float), np.array(ys, float))
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros(len(x))
    m[0], m[-1] = (d[0], d[-1])
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            a, b = (2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1])
            m[i] = (a + b) / (a / d[i - 1] + b / d[i])

    def f(q):
        q = np.clip(np.asarray(q, float), x[0], x[-1])
        i = np.clip(np.searchsorted(x, q, side='right') - 1, 0, len(h) - 1)
        t = (q - x[i]) / h[i]
        return (1 + 2 * t) * (1 - t) ** 2 * y[i] + t * (1 - t) ** 2 * h[i] * m[i] + t * t * (3 - 2 * t) * y[i +
                1] + t * t * (t - 1) * h[i] * m[i + 1]
    return f


def outline_of(p, tris, axis, along, values):
    """Smallest and largest `axis` of the mesh cut at each value of `along`."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    a, b = (p[e[:, 0]], p[e[:, 1]])
    out = []
    for v in values:
        u, w = (a[:, along] - v, b[:, along] - v)
        k = (u * w <= 0) & (u != w)
        x = a[k, axis] + (b[k, axis] - a[k, axis]) * u[k] / (u[k] - w[k])
        out.append((x.min(), x.max()) if len(x) else (np.nan, np.nan))
    return np.array(out)


# Rows down from the iris, reach ahead of the ear or out from the middle; `front` is the middle line without the nose
MAN = dict(front=[(-1.02, -0.06), (-1.0, 0.16), (-0.95, 0.35), (-0.86, 0.54), (-0.72, 0.7), (-0.55, 0.785), (-0.4,
        0.822), (-0.27, 0.84), (-0.18, 0.842), (-0.05, 0.8), (0.1, 0.79), (0.25, 0.8), (0.42, 0.835), (0.5, 0.835),
        (0.565, 0.86), (0.625, 0.835), (0.68, 0.842), (0.77, 0.79), (0.87, 0.805), (0.95, 0.775), (1.0, 0.7), (1.03,
        0.6)], nose=[(-0.16, 0), (-0.06, 0.012), (0.05, 0.06), (0.15, 0.115), (0.25, 0.165), (0.31, 0.185), (0.345,
        0.172), (0.385, 0.09), (0.425, 0.012), (0.46, 0)], back=[(-1.02, -0.06), (-1.0, -0.28), (-0.95, -0.45),
        (-0.85, -0.62), (-0.7, -0.76), (-0.5, -0.855), (-0.25, -0.885), (0, -0.84), (0.2, -0.74), (0.4,
        -0.63), (0.55, -0.59), (1.03, -0.55)], wide=[(-1.02, 0), (-1.0, 0.19), (-0.95, 0.335), (-0.85, 0.475), (-0.7,
        0.585), (-0.5, 0.665), (-0.3, 0.695), (-0.1, 0.695), (0.1, 0.68), (0.3, 0.65), (0.45, 0.62), (0.62, 0.565),
        (0.75, 0.505), (0.85, 0.415), (0.93, 0.3), (1.0, 0.14), (1.03, 0.08)], mid=[(-1.02, -0.06), (-0.5,
        -0.05), (0, -0.02), (0.3, 0.02), (0.5, 0.07), (0.62, 0.13), (0.75, 0.26), (0.85, 0.38), (0.93, 0.49), (1.0,
        0.57), (1.03, 0.58)], flat=[(-1.02, 2), (-0.5, 2.15), (-0.2, 2.35), (0.1, 2.25), (0.4, 2.05), (0.7, 2.0),
        (0.85, 2.15), (1.0, 2.3)], eye=0.283, ridge=0.02, socket=0.045, bone=0.03, lips=1.0, neck=1.0, nose_w=[(-0.1,
        0.05), (0.05, 0.06), (0.2, 0.085), (0.3, 0.115), (0.385, 0.125), (0.45, 0.13)], ala=(0.145, 0.355, 0.05),
        mouth=0.225)


def shell(P):
    """The head of the measures `P` as functions: (its size at a row, a point thrown onto it, how far
    ahead the face is)"""
    f = {k: pchip(*zip(*P[k])) for k in ('front', 'nose', 'back', 'wide', 'mid', 'flat', 'nose_w')}

    def around(y):
        """half width, middle, reach ahead, reach back, how flat"""
        m = f['mid'](y)
        return (f['wide'](y), m, f['front'](y) - m, m - f['back'](y), f['flat'](y))

    def level(q):
        x, y, z = q
        w, m, a, b, n = around(y)
        if y <= -1.02 or w < 1e-06:
            return 9.0
        d = a if z > m else b
        n = n if z > m else 2.0
        return (abs(x) / w) ** n + (abs(z - m) / max(d, 1e-06)) ** n

    def project(q, c=(0, -0.2, 0.0)):
        c = np.array(c)
        d = np.array(q, float) - c
        lo, hi = (0.0, 4.0)
        for _ in range(50):
            t = (lo + hi) / 2
            if level(c + t * d) < 1:
                lo = t
            else:
                hi = t
        return c + lo * d
    g = lambda v, s: np.exp(-(v / s) ** 2 / 2)

    def ahead(x, y):
        w, m, a, _, n = around(y)
        x = abs(x)
        s = m + a * max(1 - min(x / w, 1) ** n, 0) ** (1 / n)
        E = P['eye']
        # sockets with the ball in them, brow ridge, cheekbone, the hollow beside the mouth
        s -= P['socket'] * np.exp(-(((x - 0.235) / 0.15) ** 2 + ((y + 0.01) / 0.115) ** 2) / 1.6)
        s += 0.035 * np.exp(-(((x - E) / 0.105) ** 2 + ((y - 0.0) / 0.075) ** 2) / 1.2)
        s += P['ridge'] * np.exp(-(((x - 0.27) / 0.17) ** 2 + ((y + 0.215) / 0.085) ** 2) / 1.5)
        s += P['bone'] * np.exp(-(((x - 0.45) / 0.13) ** 2 + ((y - 0.22) / 0.1) ** 2) / 1.5)
        s -= 0.02 * np.exp(-(((x - 0.4) / 0.1) ** 2 + ((y - 0.62) / 0.13) ** 2) / 1.5)
        # the nose, its wings and nostrils
        k = f['nose'](y) if -0.16 < y < 0.46 else 0
        b = f['nose_w'](y)
        s += k * max(1 - (x / (2.1 * b)) ** 2, 0) ** 1.6 if k else 0
        ax, ay, ah = P['ala']
        s += ah * np.exp(-(((x - ax + 0.02) / 0.045) ** 2 + ((y - ay) / 0.05) ** 2) / 1.3)
        s -= 0.035 * np.exp(-(((x - 0.075) / 0.035) ** 2 + ((y - 0.415) / 0.022) ** 2) / 1.2)
        # lips: fuller in the middle, drawn back at the corners; the groove above them; the chin
        c = P['mouth']
        t = np.clip(1 - (x / c) ** 2, 0, 1)
        L = P['lips']
        s += L * (0.014 * g(y - 0.58, 0.026) + 0.018 * g(y - 0.675, 0.03)) * t - 0.016 * g(y - 0.622,
                0.016) * np.clip(1 - (x / (c * 1.15)) ** 4, 0, 1)
        s -= 0.01 * np.exp(-(((x - c - 0.01) / 0.05) ** 2 + ((y - 0.622) / 0.05) ** 2))
        s -= 0.01 * np.exp(-((x / 0.03) ** 2 + ((y - 0.49) / 0.05) ** 2)) * L
        s += 0.012 * np.exp(-((x / 0.13) ** 2 + ((y - 0.87) / 0.07) ** 2))
        return s
    return (around, project, ahead)


# corner of the head -> where it is in the face, from the front
FRONT = {32: (0, -0.09), 33: (0.055, -0.1), 36: (0, 0.08), 37: (0.05, 0.085), 40: (0, 0.31), 41: (0.065, 0.3),
        44: (0, 0.385), 45: (0.165, 0.37), 48: (0, 0.43), 49: (0.115, 0.435), 72: (0.15, -0.165), 95: (0.25,
        -0.19), 116: (0.36, -0.185), 137: (0.465, -0.13), 163: (0.51, -0.025), 166: (0.505, 0.06), 143: (0.46, 0.15),
        122: (0.36, 0.18), 101: (0.26, 0.18), 78: (0.18, 0.14), 76: (0.115, 0.06), 74: (0.105, -0.045), 222: (0.14,
        -0.012), 221: (0.142, 0.02), 211: (0.185, -0.055), 212: (0.25, -0.082), 213: (0.33, -0.082), 214: (0.395,
        -0.05), 215: (0.432, -0.012), 216: (0.432, 0.018), 217: (0.395, 0.05), 218: (0.33, 0.07), 219: (0.25, 0.07),
        220: (0.185, 0.05), 223: (0.245, -0.025), 224: (0.245, 0.022), 225: (0.33, -0.025), 226: (0.33,
        0.022), 227: (0, 0.558), 228: (0.09, 0.553), 229: (0.215, 0.603), 230: (0.215, 0.642), 231: (0.095, 0.7),
        232: (0, 0.705), 80: (0.31, 0.45), 100: (0.42, 0.52), 121: (0.52, 0.42), 54: (0, 0.87), 55: (0.12,
        0.865), 84: (0.24, 0.83), 103: (0.345, 0.77), 124: (0.435, 0.66), 25: (0, -0.44), 26: (0.17, -0.44),
        68: (0.31, -0.44), 91: (0.42, -0.43), 24: (0, -0.8), 27: (0.1, -0.8)}


# the rows of the jaw's edge
JAW = {11: 1.0, 12: 0.985, 83: 0.94, 105: 0.865, 126: 0.77, 147: 0.655}


# under the jaw, down to the neck: x, y, z
UNDER = {67: (0, 1.03, 0.54), 66: (0.13, 1.015, 0.5), 90: (0.23, 0.97, 0.41), 111: (0.32, 0.89, 0.29), 132: (0.4,
        0.79, 0.16), 156: (0.465, 0.665, 0.04), 13: (0, 1.1, 0.37), 14: (0.13, 1.075, 0.345), 15: (0.245, 1.015,
        0.265), 16: (0.335, 0.925, 0.155), 17: (0.395, 0.81, 0.02), 18: (0.42, 0.7, -0.14), 19: (0.405, 0.605,
        -0.29), 20: (0.345, 0.53, -0.43), 21: (0.23, 0.48, -0.53), 22: (0.09, 0.455, -0.57), 23: (0, 0.45, -0.58)}


# where the head meets the trunk's neck
RING = [(0, 1.185, 0.335), (0.13, 1.17, 0.315), (0.25, 1.13, 0.245), (0.335, 1.07, 0.145), (0.39, 0.99, 0.01),
        (0.415, 0.92, -0.14), (0.4, 0.86, -0.29), (0.345, 0.81, -0.425), (0.235, 0.775, -0.515), (0.09, 0.755,
        -0.56), (0, 0.75, -0.565)]


def build(P, level=1):
    """(corners, faces) of the right half of a head: the smooth base's head laid onto the shell, finer at the face"""
    around, project, ahead = shell(P)
    n = len(OLD)
    new = np.full((n, 3), np.nan)
    for i, (x, y) in FRONT.items():
        new[i] = (x, y, ahead(x, y))
    for i, q in UNDER.items():
        new[i] = q
    for i, y in JAW.items():
        w, m, a, *_ = around(y)
        new[i] = (0, y, m + 0.75 * a) if i == 11 else (w, y, m)
    for k, q in enumerate(RING):
        new[255 + k] = q
    ear = list(range(233, 255))
    roots = [193, 194, 195, 197, 199, 200, 202, 203, 205, 207]
    o = OLD[ear + roots]
    lo, hi = (o.min(0), o.max(0))
    # the ear: its height and depth to a real one's
    top, low, deep, out = P['ear']
    yz = lambda q: (top + (q[1] - lo[1]) / (hi[1] - lo[1]) * (low - top), 0.02 + (q[2] - hi[2]) / (hi[2] - lo[2]) * deep)
    for i in roots:
        y, z = yz(OLD[i])
        w, m, a, b, k = around(y)
        d = a if z > m else b
        e = k if z > m else 2
        new[i] = (w * max(1 - abs((z - m) / d) ** e, 0) ** (1 / e), y, z)
    r_old, r_new = (OLD[roots], new[roots])
    near = lambda R, q: np.interp(q[1], *zip(*sorted(((v[1], v[0]) for v in R))))
    stands = {i: OLD[i][0] - near(r_old, OLD[i]) for i in ear}
    far = max(stands, key=stands.get)
    most = out - near(r_new, (0, yz(OLD[far])[0]))
    for i in ear:
        y, z = yz(OLD[i])
        new[i] = (near(r_new, (0, y)) + most * max(stands[i] / stands[far], 0) ** .6, y, z)
        w, m, a, b, k = around(y)
        d = a if z > m else b
        e = k if z > m else 2
        new[i][0] = max(new[i][0], w * max(1 - abs((z - m) / d) ** e, 0) ** (1 / e) + 0.022)
    known = ~np.isnan(new[:, 0])
    # everything else goes along (thin plate in three dimensions), then onto the shell
    A = OLD[known]
    mirror = A * (-1, 1, 1)
    A2 = np.concatenate([A, mirror[A[:, 0] > 0]])
    D = new[known] - A
    D2 = np.concatenate([D, (D * (-1, 1, 1))[A[:, 0] > 0]])
    K = lambda p, q: np.linalg.norm(p[:, None] - q[None], axis=2)
    m = len(A2)
    T = lambda p: np.concatenate([np.ones((len(p), 1)), p], 1)
    M = np.block([[K(A2, A2) + 1e-06 * np.eye(m), T(A2)], [T(A2).T, np.zeros((4, 4))]])
    c = np.linalg.solve(M, np.concatenate([D2, np.zeros((4, 3))]))
    rest = np.nonzero(~known)[0]
    new[rest] = OLD[rest] + K(OLD[rest], A2) @ c[:m] + T(OLD[rest]) @ c[m:]
    for i in rest:
        x, y, z = new[i]
        w, m, a, b, k = around(y)
        d = a if z > m else b
        e = k if z > m else 2
        s = 1 - abs((z - m) / d) ** e
        new[i] = (w * s ** (1 / e), y, z) if s > 0.25 and x > 0.4 and (y > -0.5) else project(new[i])
    # below the ear, apart from one another
    for i, y, z in ((207, 0.315, -0.2), (208, 0.455, -0.165), (209, 0.475, -0.035)):
        w, m, a, b, k = around(y)
        d = a if z > m else b
        e = k if z > m else 2
        new[i] = (w * max(1 - abs((z - m) / d) ** e, 0) ** (1 / e), y, z)
    new[OLD[:, 0] == 0, 0] = 0
    faces = [list(f) for f in FACES]
    new = [*new]
    if level:
        # twice as fine from the brows to the chin
        fine = {i for i in FRONT if i not in (24, 27)} | {11, 12, 83, 105}
        new, faces = finer(new, faces, lambda f: set(f) <= fine, ahead)
        new = relaxed(new, faces, n, ahead)
        near = lambda f: (lambda x, y,
                z: x < 0.27 and 0.53 < y < 0.73 or (x < 0.2 and 0.24 < y < 0.46))(*np.mean([new[i] for i in f], 0))
        k = len(new)
        new, faces = finer(new, faces, lambda f: max(f) >= n and near(f), ahead)
        new = relaxed(new, faces, k, ahead)
        out = []
        # a bent quad is cut along the way that lies on the face
        for f in faces:
            q = np.array([new[i] for i in f])
            c = q.mean(0)
            if len(f) == 4 and c[2] > 0.35 and (c[1] < 0.9) and all((abs(v[2] - ahead(v[0],
                    v[1])) < 0.02 for v in q)):
                off = [abs((a + b)[2] / 2 - ahead(*(a + b)[:2] / 2)) for a, b in ((q[0], q[2]), (q[1], q[3]))]
                first = off[0] <= off[1] + 0.006
                t = ((0, 1, 2), (0, 2, 3)) if first else ((1, 2, 3), (1, 3, 0))
                up = lambda t: np.cross(q[t[1]] - q[t[0]], q[t[2]] - q[t[0]])[:2] * 0 + np.cross(q[t[1]] - q[t[0]],
                        q[t[2]] - q[t[0]])[2]
                other = ((1, 2, 3), (1, 3, 0)) if first else ((0, 1, 2), (0, 2, 3))
                if max(up(t[0])[0] * np.sign(1), up(t[1])[0]) >= 0 > max(up(other[0])[0], up(other[1])[0]):
                    t = other
                out += [[f[i] for i in v] for v in t]
            else:
                out.append(f)
        faces = out
        new = unfolded(new, faces, n, ahead)
        for f in faces:
            q = np.array([new[i] for i in f])
            if q[:, 2].min() > 0.45 and q[:, 1].max() < 0.9:
                s = sum((q[i - 1][0] * q[i][1] - q[i][0] * q[i - 1][1] for i in range(len(q))))
                if s > -1e-06:
                    raise RuntimeError(f'the face is folded at {q.round(3).tolist()}')
    return (np.array(new), faces)


def finer(new, faces, pick, ahead):
    """Quads that are picked become four, those beside them take the new corners in."""
    inner = [f for f in faces if len(f) == 4 and pick(f)]
    mids = {}
    key = {tuple(f) for f in inner}
    new = [*new]
    on = lambda q: np.array([q[0], q[1], ahead(q[0], q[1])]) if abs(q[2] - ahead(q[0], q[1])) < 0.12 else q

    def mid(a, b):
        k = frozenset((a, b))
        if k not in mids:
            mids[k] = len(new)
            new.append(on((new[a] + new[b]) / 2))
        return mids[k]
    out = []
    for f in faces:
        if tuple(f) in key:
            c_ = len(new)
            new.append(on(np.mean([new[i] for i in f], 0)))
            e = [mid(f[i], f[(i + 1) % 4]) for i in range(4)]
            out += [[f[i], e[i], c_, e[i - 1]] for i in range(4)]
        else:
            out.append(f)
    done = []
    for f in out:
        ring = [v for a, b in zip(f, [*f[1:], f[0]]) for v in (a, mids.get(frozenset((a, b)))) if v is not None]
        done += [f] if len(ring) == len(f) else cut_up(ring, new)
    return (new, done)


def relaxed(new, faces, first, ahead, steps=6):
    """New corners between their neighbours, on the face"""
    near = {}
    for f in faces:
        for a, b in zip(f, [*f[1:], f[0]]):
            near.setdefault(a, set()).add(b)
            near.setdefault(b, set()).add(a)
    of = {}
    for f in faces:
        for a in f:
            of.setdefault(a, []).append(f)

    def flat(f):
        """The sharpest corner seen from the front, below 0 where it is folded"""
        q = [new[i][:2] for i in f]
        out = 9
        for i in range(len(q)):
            a, b = (q[i - 1] - q[i], q[(i + 1) % len(q)] - q[i])
            out = min(out, (a[0] * b[1] - a[1] * b[0]) / max(np.hypot(*a) * np.hypot(*b), 1e-09))
        return out
    new = [np.array(v, float) for v in new]
    free = [i for i in range(first, len(new)) if abs(new[i][2] -
            ahead(*new[i][:2])) < 0.02 and 0.02 < new[i][1] < 0.9 and (not (0.5 < new[i][1] < 0.74 and new[i][0] < 0.3))]
    for _ in range(steps):
        for i in free:
            m = np.mean([new[j][:2] for j in near[i]], 0)
            x, y = 0.5 * new[i][:2] + 0.5 * m
            x = 0 if new[i][0] == 0 else x
            was, least = (new[i], min((flat(f) for f in of[i])))
            new[i] = np.array([x, y, ahead(x, y)])
            if min((flat(f) for f in of[i])) < min(least, 0.06):
                new[i] = was
    return new


def unfolded(new, faces, first, ahead, least=0.12):
    """New corners whose triangles are folded or nearly so, seen from the front, moved to where all
    are as blunt as can be"""
    of = {}
    for f in faces:
        for a in f:
            of.setdefault(a, []).append(f)

    def worst(i):
        out = 9
        for f in of[i]:
            q = [new[k][:2] for k in f]
            for k in range(len(q)):
                a, b = (q[k - 1] - q[k], q[(k + 1) % len(q)] - q[k])
                out = min(out, (a[0] * b[1] - a[1] * b[0]) / max(np.hypot(*a) * np.hypot(*b), 1e-09))
        return out
    free = [i for i in range(first, len(new)) if new[i][2] > 0.45 and new[i][1] < 0.9 and (abs(new[i][2] -
            ahead(*new[i][:2])) < 0.02)]
    for _ in range(4):
        for i in free:
            w = worst(i)
            if w >= least:
                continue
            was = best = new[i]
            for r in (0.004, 0.008, 0.015, 0.025, 0.035):
                for a in np.arange(0, 2 * np.pi, np.pi / 8):
                    x, y = (was[0] + r * np.cos(a) * (was[0] != 0), was[1] + r * np.sin(a))
                    if x < 0:
                        continue
                    new[i] = np.array([x, y, ahead(x, y)])
                    v = worst(i)
                    if v > w + 0.02:
                        w, best = (v, new[i])
                if w >= least:
                    break
            new[i] = best
    return new


def cut_up(ring, new):
    """Any ring into triangles, shortest cuts first"""
    n = len(ring)
    p = np.array([new[i] for i in ring])
    up = sum((np.cross(p[i] - p[0], p[(i + 1) % n] - p[0]) for i in range(n)))
    up = up / np.linalg.norm(up)
    flat = p[:, 2].min() > 0.45 and p[:, 1].max() < 0.9 and (abs(up[2]) > 0.1)

    def fair(a, b, c):
        """how blunt its sharpest corner is; below 0 where it is turned over"""
        v = np.cross(p[b] - p[a], p[c] - p[a])
        e = max(((p[a] - p[b]) ** 2).sum(), ((p[b] - p[c]) ** 2).sum(), ((p[c] - p[a]) ** 2).sum())
        q = np.linalg.norm(v) / e
        ok = v[2] * up[2] > 0 if flat else v @ up > 0.5 * np.linalg.norm(v)
        return q if ok else -1 + q

    @lru_cache(None)
    def best(i, j):
        if j - i < 2:
            return (9.0, ())
        return max(((min(best(i, k)[0], best(k, j)[0], fair(i, k, j)), best(i, k)[1] + best(k, j)[1] + ((i, k,
                j),)) for k in range(i + 1, j)), key=lambda q: q[0])
    return [[ring[i] for i in t] for t in best(0, n - 1)[1]]


# the rows of the smooth bases' marks that the body is stretched between
ORDER = ('neck', 'shoulder', 'armpit', 'chest', 'waist', 'crotch', 'knee', 'ankle', 'sole')


WOMAN = {**MAN, 'front': [(-1.02, -0.06), (-1.0, 0.16), (-0.95, 0.35), (-0.86, 0.54), (-0.72, 0.7), (-0.55, 0.785),
        (-0.4, 0.815), (-0.27, 0.825), (-0.18, 0.82), (-0.05, 0.775), (0.1, 0.765), (0.25, 0.78), (0.42, 0.82), (0.5,
        0.825), (0.565, 0.86), (0.625, 0.835), (0.68, 0.845), (0.77, 0.785), (0.87, 0.79), (0.95, 0.76), (1.0,
        0.685), (1.03, 0.58)], 'nose': [(-0.16, 0), (-0.06, 0.01), (0.05, 0.045), (0.15, 0.095), (0.25, 0.145),
        (0.31, 0.17), (0.345, 0.155), (0.385, 0.075), (0.42, 0.01), (0.45, 0)], 'nose_w': [(-0.1, 0.045), (0.05,
        0.05), (0.2, 0.07), (0.3, 0.095), (0.385, 0.105), (0.45, 0.11)], 'ala': (0.125, 0.355, 0.04),
        'wide': [(-1.02, 0), (-1.0, 0.19), (-0.95, 0.335), (-0.85, 0.475), (-0.7, 0.585), (-0.5, 0.66), (-0.3,
        0.685), (-0.1, 0.68), (0.1, 0.66), (0.3, 0.62), (0.45, 0.575), (0.62, 0.505), (0.75, 0.435), (0.85, 0.345),
        (0.93, 0.24), (1.0, 0.11), (1.03,
        0.06)], 'eye': 0.29, 'ridge': 0.0, 'socket': 0.035, 'bone': 0.03, 'lips': 1.15, 'mouth': 0.225, 'neck': 0.86}


# (the smooth base whose corners are laid onto the body, the face that goes on its head, the height in metres)
KINDS = dict(woman=('anime_semi_realistic', WOMAN, 1.65), man=('anime_semi_realistic_man', MAN, 1.75))
NECK = .148         # the row in which the head's skin meets the trunk's, in shares of the height


def body(kind):
    """What life.py measured on the body, as this file's curves and rows"""
    base, face, height = KINDS[kind]
    M = json.loads((life.BODIES / f'measures_{kind}.json').read_text('utf8'))
    rows, arm = M['rows'], M['arm']
    ok = np.array(rows['row']) > NECK
    line = lambda v: list(zip(np.array(rows['row'])[ok], even(np.array(rows[v])[ok])))
    # the head, in its own units: from the irises to the chin
    h = {k: np.array(v) for k, v in M['head'].items()}
    chin = h['row'][np.nonzero((np.diff(h['front']) < -.015) & (h['row'][1:] > .12))[0][0]]
    u = chin / 2.02
    iris, z0 = 1.02 * u, h['ear'][4] - .02 * u
    at = lambda v, y: float(np.interp(iris + y * u, h['row'], even(h[v]))) / u - (0 if v == 'out' else z0 / u)
    P = {**face}
    lift = {y: at('front', y) - pchip(*zip(*face['front']))(y) for y in (-.18, .77)}
    P['front'] = [(y, v) if y < -.96 else (y, v + float(np.interp(y, *zip(*lift.items())))) if y > .9 or -.18 < y < .77 else (y, at('front', y)) for y, v in face['front']]
    P['back'] = [(y, v) if y < -.96 else (y, at('back', min(y, .9))) for y, v in face['back']]
    wide = pchip(*zip(*face['wide']))
    P['wide'] = [(y, v) if y < -.96 else (y, at('out', y) if y < .7 else v * at('out', .7) / wide(.7)) for y, v in face['wide']]
    P['ear'] = ((h['ear'][0] - iris) / u, (h['ear'][1] - iris) / u, min((h['ear'][4] - h['ear'][3]) / u, .42), h['ear'][2] / u - .02)
    return dict(base=base, head=P, u=u, z0=z0, height=height, rows={**M['marks'], 'neck': NECK}, wide=line('out'), inner=line('inner'), front=line('front'), back=line('back'),
                joint=arm['shoulder'], arm=(arm['elbow'], arm['wrist'], arm['fingertip']), limb=arm, hand=M['hand'])


def even(v):
    return np.convolve(np.pad(v, 1, 'edge'), (.25, .5, .25), 'valid')


def split(m):
    """The trunk and the feet of a smooth base twice as fine, up to the ring of its neck. What is beside it takes the new corners in."""
    p, k = [np.array(q, float) for q in m['points']], len(m['points'])
    head = {v for f, q in zip(m['faces'], m['parts']) if q == 'head' for v in f}
    fine = {i for i, (f, q) in enumerate(zip(m['faces'], m['parts'])) if q in ('torso', 'foot') and len(f) == 4 and not head & set(f)}
    mids, new = {}, {}
    for i in fine:
        f = m['faces'][i]
        for a, b in zip(f, [*f[1:], f[0]]):
            if frozenset((a, b)) not in mids:
                mids[frozenset((a, b))] = len(p)
                p.append((p[a] + p[b]) / 2)
        new[i] = len(p)
        p.append(np.mean([p[v] for v in f], 0))
    n, out = len(p) - k, dict(faces=[], parts=[], regions=[])
    for i, (f, part, region) in enumerate(zip(m['faces'], m['parts'], m['regions'])):
        e = [mids.get(frozenset((a, b))) for a, b in zip(f, [*f[1:], f[0]])]
        if i in fine:
            got = [[f[j], e[j], new[i], e[j - 1]] for j in range(4)]
        elif len(f) == 4 and sum(v is not None for v in e) == 1:
            j = next(j for j, v in enumerate(e) if v is not None)
            a, b, c, d = f[j:] + f[:j]
            got = [[a, e[j], d], [e[j], c, d], [e[j], b, c]]
        elif any(v is not None for v in e):
            ring = [v for a, b in zip(f, e) for v in (a, b) if v is not None]
            first = next(j for j, v in enumerate(ring) if v >= k + len(m['limb']) or v in mids.values())
            ring = ring[first:] + ring[:first]
            got = [[ring[0], ring[j], ring[j + 1]] for j in range(1, len(ring) - 1)]
        else:
            got = [f]
        far = lambda v, q: v if v < k or q else v + n
        own = {v for v in e if v is not None} | ({new[i]} if i in fine else set())
        out['faces'] += [[far(v, v in own) for v in g] for g in got]
        out['parts'] += [part] * len(got)
        out['regions'] += [region] * len(got)
    return {**m, **out, 'points': np.array(p)}


def spots(kind, eye, mouth):
    """Where the marks of the face are on its shell: from the middle, down from the irises."""
    woman = kind == 'woman'
    lid = .052 if woman else .042
    return dict(eye_outer=(eye + .135, -.012), eye_inner=(eye - .135, .012), eye_top=(eye, -lid), eye_bottom=(eye, lid), iris=(eye, 0),
                brow_inner=(.115, -.185) if woman else (.1, -.165), brow_outer=(.46, -.215 if woman else -.2), nose_bridge=(0, .05), nose_base=(0, .43),
                mouth_corner=(mouth, .622), mouth_middle=(0, .622), chin=(0, 1), cheek=(.45, .33))


def make(kind):
    """The whole body: trunk and limbs of the smooth base brought to the measures of body() and laid onto the body
    that was measured, with the head of build()"""
    B = body(kind)
    d, m = half(B['base'])
    P = d['points']
    m = split(m)
    p = np.array(m['points'])
    limb = np.array(m['limb'])
    k = len(p)
    row = lambda a: P[a]['middle'][1] if 'middle' in P[a] else P[a]['left'][1]
    top, H = (row('crown'), row('sole') - row('crown'))
    zero = d['views']['front']['zero']
    u, z0 = B['u'] * H, B['z0'] * H
    iris = top + 1.02 * u
    old = [row(a) for a in ORDER]
    old[5] = max((q[1] for q in p if q[0] == 0 and q[1] > row('waist'))) + 1
    new = [top + B['rows'].get(a, 1) * H for a in ORDER]
    y_ = lambda y: float(np.interp(y, old, new)) + (y - old[0] if y < old[0] else 0) + (y -
            old[-1] if y > old[-1] else 0)
    trunk_faces = [i for i, q in enumerate(m['parts']) if q != 'head']
    hv = {v for f, q in zip(m['faces'], m['parts']) if q == 'head' for v in f}
    ring = sorted(hv & {v for i in trunk_faces for v in m['faces'][i]})
    trunk = sorted({v for i in trunk_faces for v in m['faces'][i]} - {*range(k, k + len(limb))})
    cut = lambda parts: np.array([(f[0], f[i], f[i + 1]) for q, f in zip(m['parts'], m['faces']) if q in parts for i in range(1, len(f) - 1)])
    tris, legs = cut(('torso', 'leg', 'foot', 'hips')), cut(('leg', 'foot'))
    tris = tris[tris.max(1) < k]
    rows = np.arange(old[0] + 1, old[-1] - 1)
    fill = lambda v: np.interp(rows, rows[~np.isnan(v)], v[~np.isnan(v)])
    w = fill(outline_of(p, tris, 0, 1, rows)[:, 1])
    inn = fill(outline_of(p, legs, 0, 1, rows)[:, 0])
    z = outline_of(p, tris, 2, 1, rows)
    zb, zf = (fill(z[:, 0]), fill(z[:, 1]))
    T = {n: pchip(*zip(*B[n])) for n in ('wide', 'inner', 'front', 'back')}
    jo = P['shoulder']['right'][0] - zero
    jn, jy, jz = np.array(B['joint']) * H + (0, top, 0)
    out, throat = p.copy(), p[ring, 0].max()
    lo, hi = (B['rows']['shoulder'], B['rows']['armpit'] + .01)
    for i in trunk:
        x, y, c = p[i]
        Y = y_(y)
        s = (Y - top) / H
        at = lambda v: np.interp(y, rows, v)
        kw = T['wide'](max(s, hi)) * H / max(at(w) if s > hi else np.interp(old[2], rows, w), 1)
        if s < hi:
            kw = np.interp(s, [NECK, lo, hi], [T['wide'](NECK) * H / throat, .88 * jn / jo, kw])
        if y > old[5] + 2:
            a, b = (at(inn), at(w))
            q = (x - a) / max(b - a, 1)
            X = T['inner'](s) * H + q * (T['wide'](s) - T['inner'](s)) * H
            t = np.clip((y - old[5]) / 12, 0, 1)
            X = (1 - t) * x * kw + t * X
        else:
            X = x * kw
        a, b = (at(zb), at(zf))
        q = (c - a) / max(b - a, 1)
        out[i] = (X if x else 0, Y, T['back'](s) * H + q * (T['front'](s) - T['back'](s)) * H)
    # the arm: every ring as thick as the body's there, the hand in its own size
    al = np.cumsum([0] + [P[b]['right'][0] - P[a]['right'][0] for a, b in (('shoulder', 'elbow'), ('elbow', 'wrist'),
            ('wrist', 'fingertip'))])
    an = np.array([0, *B['arm']]) * H
    arm = cut(('arm', 'hand'))
    arm = arm[arm.min(1) >= k] - k
    at_, L = np.arange(limb[:, 0].min() + 1, al[2] - 1, 2.), limb.copy()
    q = [outline_of(limb, arm, axis, 0, at_) for axis in (1, 2)]
    mid = (p[:8, 2].max() + p[:8, 2].min()) / 2
    palm = np.ptp(outline_of(limb, arm, 2, 0, [al[2] + .38 * (al[3] - al[2])])[0])
    size = B['hand']['wide'] * H / palm
    of = lambda n, E: np.interp(E / H, B['limb']['along'], B['limb'][n]) * H
    for i, (e, up, c) in enumerate(limb):
        E = np.interp(e, al, an) + max(e - al[-1], 0) + min(e, 0)
        # (at its root an arm of the smooth base goes over into the chest: there it counts as it is a little farther out)
        E_, e_ = max(E, .035 * H), max(e, np.interp(.035 * H, an, al))
        was = [np.interp(e_, at_, v) for v in (q[0][:, 1], -q[0][:, 0], q[1][:, 1] - mid, mid - q[1][:, 0])]
        ku = of('above', E_) / was[0] if up > 0 else of('below', E_) / was[1]
        kc = of('ahead', E_) / was[2] if c > mid else of('behind', E_) / was[3]
        t = np.clip((e - al[2]) / (.2 * (al[3] - al[2])), 0, 1)
        L[i] = (E, up * ((1 - t) * ku + t * size), jz + (c - mid) * ((1 - t) * kc + t * size))
    q, F = build(B['head'])
    # where the head meets the neck
    order = sorted(ring, key=lambda i: -p[i][2])
    front, back = T['front'](NECK) * H, T['back'](NECK) * H
    for i, t in zip(order, np.linspace(0, np.pi, 11)):
        out[i] = (T['wide'](NECK) * H * np.sin(t) if p[i][0] else 0, y_(p[i][1]), (front + back) / 2 + (front - back) / 2 * np.cos(t))
    Q = np.stack([q[:, 0] * u, iris + q[:, 1] * u, q[:, 2] * u + z0], 1)
    pts, idx, to = [*out[trunk]], {v: j for j, v in enumerate(trunk)}, {}
    for j in range(len(Q)):
        to[j] = idx[order[j]] if j < 11 else len(pts)
        if j >= 11:
            pts.append(Q[j])
    base = len(pts)
    re = lambda v: idx[v] if v < k else base + (v - k)
    faces = [[re(v) for v in m['faces'][i]] for i in trunk_faces] + [[to[v] for v in f] for f in F]
    parts = [m['parts'][i] for i in trunk_faces] + ['head'] * len(F)
    regions = [m['regions'][i] for i in trunk_faces] + ['skin'] * len(F)
    assert all((idx[i] == i for i in range(8)))
    ear = sorted((to[v] for v in range(233, 255)))
    roots = sorted((to[v] for v in (193, 194, 195, 197, 199, 200, 202, 203, 205, 207)))
    # onto the body itself; the face and the ears go with it, the hand stays
    whole = np.concatenate([np.array(pts), np.stack([jn + L[:, 0], jy - L[:, 1], L[:, 2]], 1)])
    carried = {v for f in faces if set(f) & {*ear, *roots} for v in f}
    loose = {to[j] for j in range(11, len(Q)) if q[j, 2] > .3 and -.4 < q[j, 1] < 1.02} - carried
    hand = {base + i for i in range(len(L)) if L[i, 0] > an[2] + 1}
    share = (whole - (0, top, 0)) / H
    free = {v for f in faces for v in f} - carried - loose - hand
    # (the marks of the face are corners without a face)
    around, _, ahead = shell(B['head'])
    names, n = spots(kind, B['head']['eye'], B['head']['mouth']), len(share)
    at = [(x * B['u'], (1.02 + y) * B['u'], B['z0'] + ahead(x, y) * B['u']) for x, y in names.values()]
    sole = {idx[v] for v in trunk if p[v][1] > row('sole') - .5}
    whole = life.laid(kind, np.concatenate([share, at]), faces, free, loose, [*carried, *range(n, n + len(at))], sole) * H + (0, top, 0)
    whole, spot = whole[:n], dict(zip(names, whole[n:]))
    pts, L = whole[:base], np.stack([whole[base:, 0] - jn, jy - whole[base:, 1], whole[base:, 2]], 1)
    faces, parts, regions = uncrossed(pts, faces, parts, regions)
    return dict(points=pts, limb=L, faces=faces, parts=parts, regions=regions, ear=ear, roots=roots, u=u,
            iris=iris, top=top, H=H, zero=zero, z0=z0, spots=spot, joint=(jn, jy), arm=an, B=B, d=d, rows=dict(zip(ORDER,
            new)))


def uncrossed(p, faces, parts, regions):
    """Bent quads of the head that pierce their neighbours are cut the other way"""
    ok = [i for i, (f, q) in enumerate(zip(faces, parts)) if q == 'head' and max(f) < len(p)]
    cut = {}
    ways = lambda f: [[f[:3], [f[0], f[2], f[3]]], [[f[1], f[2], f[3]], [f[1], f[3], f[0]]]]

    def tris(i):
        f = faces[i]
        return cut.get(i) or [[f[0], f[j], f[j + 1]] for j in range(1, len(f) - 1)]

    def count(ids):
        t = np.array([t for i in ids for t in tris(i)])
        return (t, crossings(p, t))
    for i in ok:
        f = faces[i]
        if len(f) == 4:
            a, b = (np.linalg.norm(p[f[0]] - p[f[2]]), np.linalg.norm(p[f[1]] - p[f[3]]))
            cut[i] = ways(f)[int(b < a)]
    for _ in range(4):
        t, hit = count(ok)
        if not hit:
            break
        for h in hit:
            near = [i for i in ok if np.linalg.norm(p[faces[i]].mean(0) - h) < 30]
            best = len(count(near)[1])
            for i in near:
                if len(faces[i]) != 4 or not best:
                    continue
                was = cut[i]
                cut[i] = next((w for w in ways(faces[i]) if w != was))
                n = len(count(near)[1])
                if n < best:
                    best = n
                else:
                    cut[i] = was
    out = [[], [], []]
    for i, f in enumerate(faces):
        for g in cut.get(i, [f]) if i in cut and np.abs(np.linalg.det(p[f][1:] -
                p[f][0])) > 0.003 * np.linalg.norm(p[f[0]] - p[f[2]]) ** 3 else [f]:
            out[0].append(g)
            out[1].append(parts[i])
            out[2].append(regions[i])
    return out


NAMES = {'woman': ('semi_realistic', 'Semi-Realistic (woman)'), 'man': ('semi_realistic_man', 'Semi-Realistic (man)')}


def emit(kind):
    """Writes the mesh and the style, with the marks where the picture's are looked for"""
    r = make(kind)
    B, H, top, u, iris, zero, z0, d = (r[k] for k in ('B', 'H', 'top', 'u', 'iris', 'zero', 'z0', 'd'))
    p = r['points']
    j = lambda v, n=2: np.round(np.asarray(v, float), n).tolist()
    P = {}

    def both(k, x, y, z=None):
        P[k] = {'left': j([zero - x, y]), 'right': j([zero + x, y]), **({'side': j([z, y])} if z is not None else {})}

    def mid(k, y, z=None):
        P[k] = {'middle': j([zero, y]), **({'side': j([z, y])} if z is not None else {})}

    at = r['spots']
    iris, u = at['iris'][1], r['u']
    middle = np.array([q for q in p if q[0] == 0 and q[2] > z0])
    tip = max((q for q in middle if .15 * u < q[1] - iris < .5 * u), key=lambda q: q[2])
    for k in ('eye_outer', 'eye_inner', 'eye_top', 'eye_bottom', 'iris', 'brow_inner', 'brow_outer', 'mouth_corner', 'cheek'):
        both(k, *at[k])
    for k, q in (('nose_bridge', at['nose_bridge']), ('nose_tip', tip)):
        P[k] = {'side': j([q[2], q[1]])}
    mid('nose_base', at['nose_base'][1])
    mid('mouth_middle', *at['mouth_middle'][1:])
    low = max(q[1] for q in middle if q[2] > at['chin'][2] - .15 * u and q[1] < at['chin'][1] + .2 * u)         # where the chin turns under
    mid('chin', low, at['chin'][2])
    e = p[r['ear']]
    far = e[e[:, 0].argmax()]
    hi = e[e[:, 1].argmin()]
    lo = e[e[:, 1].argmax()]
    both('ear_top', *hi)
    both('ear_outer', *far)
    both('ear_bottom', *lo)
    P['ear_front'] = {'side': j([e[:, 2].max(), iris + 0.05 * u])}
    mid('crown', top, z0 - 0.06 * u)
    R = r['rows']
    trunk = np.array([(f[0], f[i], f[i + 1]) for f, q in zip(r['faces'], r['parts']) if q in ('head', 'torso') and max(f) < len(p) for i in range(1, len(f) - 1)])
    mid('neck', R['neck'], outline_of(p, trunk, 2, 1, [R['neck']])[0].mean())
    R['crotch'] = max(p[i][1] for f in r['faces'] for i in f if i < len(p) and p[i][0] == 0)
    jx, jy = r['joint']
    hole = p[:8]
    both('shoulder', jx, jy, (hole[:, 2].max() + hole[:, 2].min()) / 2)
    P['armpit'] = {k: v for k, v in ((q, j([zero + s * hole[0, 0] * 1.0, R['armpit']])) for q, s in (('left', -1),
            ('right', 1)))}
    for k, x in zip(('elbow', 'wrist', 'fingertip'), r['arm'][1:]):
        P[k] = {'left': j([zero - jx - x, jy]), 'right': j([zero + jx + x, jy])}
    T = {n: pchip(*zip(*B[n])) for n in ('wide', 'inner', 'front', 'back')}
    s = lambda k: (R[k] - top) / H
    mid('chest', R['chest'], T['front'](s('chest')) * H)
    both('waist', T['wide'](s('waist')) * H, R['waist'], T['back'](s('waist')) * H)
    hip, seat = s('crotch') - .005, B['rows']['seat']
    both('hip', T['wide'](hip) * H, top + hip * H)
    P['hip']['side'] = j([T['back'](seat) * H, top + seat * H])
    P['crotch'] = {'middle': j([zero, R['crotch']]), 'side': j([T['front'](s('crotch')) * H, R['crotch']])}
    for k in ('knee', 'ankle'):
        v = s(k)
        both(k, (T['wide'](v) + T['inner'](v)) / 2 * H, R[k], (T['front'](v) + T['back'](v)) / 2 * H)
    feet = np.array([p[i] for f, q in zip(r['faces'], r['parts']) if q == 'foot' for i in f])
    a, b = (feet[feet[:, 2].argmin()], feet[feet[:, 2].argmax()])
    low = feet[:, 1].max()
    P['heel'] = {'side': j([a[2], a[1]])}
    P['toe'] = {'side': j([b[2], b[1]])}
    mid('sole', low, (a[2] + b[2]) / 2)
    order = list(d['points'])
    P = {k: P[k] for k in order}
    stem, title = NAMES[kind]
    views = {'front': {'zero': zero}, 'side': {'zero': 0.0, 'facing': 1}}
    mesh = {'points': j(p, 3), 'limb': j(r['limb'], 3), 'faces': [list(map(int, f)) for f in r['faces']],
            'parts': r['parts'], 'regions': r['regions'], 'ear': r['ear'], 'roots': r['roots']}
    q = np.concatenate([p, np.stack([jx + r['limb'][:, 0], jy - r['limb'][:, 1], r['limb'][:, 2]], 1)])
    wide = q[:, 0].max()
    y = lambda k: j(P[k]['middle'][1], 1)
    m = dict(crown=y('crown'), neck=y('neck'), crotch=y('crotch'), sole=y('sole'))
    views2 = {'front': {'zero': zero, 'measure': dict(box=j([zero - wide, top, zero + wide, low], 1), **m, zero=zero,
            left=j(zero - u, 1), right=j(zero + u,
            1))}, 'side': {'zero': 0.0, 'facing': 1, 'measure': dict(box=j([q[:, 2].min(), top, q[:, 2].max(),
            low], 1), **m, zero=0.0, left=j(-u, 1), right=j(u, 1), facing=1)}}
    skull = np.array([(f[0], f[i], f[i + 1]) for f, q in zip(r['faces'], r['parts']) if q == 'head' and not {*r['ear']} & set(f) for i in range(1, len(f) - 1)])
    jaw = j(outline_of(p, skull, 0, 1, iris + np.arange(0.45, 0.76, 0.05) * u)[:, 1] / u, 3)
    style = {'format': 'sculpt-style', 'version': 1, 'title': title, **({} if kind == 'woman' else {'auto': False}),
            'from': stem, 'height': B['height'], 'jaw': jaw, 'views': views2, 'points': P, 'human': True}
    style['proportions'] = character.proportions({**style, 'height': B['height']})
    (character.HERE / 'styles' / f'{stem}.json').write_text(json.dumps(style, indent=1), 'utf8')
    (character.HERE / f'mesh_{stem}.json').write_text(json.dumps({'from': stem, 'views': views,
            'points': P, 'mesh': mesh}, separators=(',', ':')), 'utf8')
    print(stem, len(p), len(r['limb']), len(r['faces']), style['proportions'])


if __name__ == '__main__':
    for kind in sys.argv[1:] or NAMES:
        emit(kind)
