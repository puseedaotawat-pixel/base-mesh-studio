"""Stage 4: a clean low-poly head wrapped onto the sculpted surface.

    python make_head.py <id>

The layout is a cube cut into cells: its front is the face, where the cells of
each eye and of the mouth are replaced by closed loops, and a block on each side
is replaced by an ear. Everything is quads.
"""
import json
import sys

import numpy as np

import checks
import outline
import sdf
from head import build_head, ear, with_chin, with_face
from mesher import Mesh, write_obj
from subject import FLOOR, OUT, SCALE as S, SIDE_Z, extra, front, picture
from skull import asymmetry, compare, skull

NX, NY, NZ = 6, 8, 5      # cells: middle to side, forehead to chin, back to front
CENTRE = np.array([0, (FLOOR - 190) * S, (668 - SIDE_Z) * S])

# Where the marks lie on the head this table was drawn for (offset, row). Another
# face bends the table along with its own marks.
DRAWN = {"eye_outer": (71.75, 227), "eye_inner": (25.3, 215), "eye_top": (45.5, 203),
         "eye_bottom": (45.25, 245.5), "brow_inner": (27.25, 174), "brow_outer": (71.9, 179.5),
         "nose_base": (0, 249), "mouth_corner": (14.4, 266.8), "mouth_middle": (0, 271.5),
         "chin": (0, 299), "ear_top": (97, 210.7), "ear_bottom": (81.25, 262.5)}


def bend():
    """Smooth map (thin plate) from the table's face to this one's."""
    src = np.array(list(DRAWN.values()), float)
    dst = np.array([front(k) for k in DRAWN])
    move = dst - src
    if np.abs(move).max() < 0.5:
        return lambda x, y: (x, y)
    side = src[:, 0] > 0
    src, move = (np.concatenate([a, a[side] * (-1, 1)]) for a in (src, move))

    def kernel(p):
        r2 = ((p[:, None] - src[None]) ** 2).sum(2)
        return r2 * np.log(np.maximum(r2, 1e-9)) / 2
    one = lambda p: np.concatenate([np.ones((len(p), 1)), p / 100], 1)
    n = len(src)
    a = np.zeros((n + 3, n + 3))
    a[:n, :n] = kernel(src) + 40 * np.eye(n)      # smooth rather than exact
    a[:n, n:], a[n:, :n] = one(src), one(src).T
    w = np.linalg.solve(a, np.concatenate([move, np.zeros((3, 2))]))

    def at(x, y):
        p = np.array([[x, y]], float)
        d = (kernel(p) @ w[:n] + one(p) @ w[n:])[0]
        return (x + d[0] if x else 0.0), y + d[1]
    return at


BEND = bend()

# Where the face's lattice points go: (column, row) -> front-view pixels
# (sideways offset, image row). Points not listed settle by themselves.
_box = {k: front(k) for k in ("eye_outer", "eye_inner", "eye_top", "eye_bottom")}
EYE = extra("eye", ((_box["eye_outer"][0] + _box["eye_inner"][0]) / 2,
                    (_box["eye_top"][1] + _box["eye_bottom"][1]) / 2))
EYE_X = extra("eye_x", (_box["eye_outer"][0] - _box["eye_inner"][0]) / 46.45)
EYE_Y = extra("eye_y", (_box["eye_bottom"][1] - _box["eye_top"][1]) / 42.5)
FACE = {
    (0, 2): (0, 203), (1, 2): (13, 203),
    (0, 3): (0, 223), (1, 3): (8.5, 220),
    (0, 4): (0, 237), (1, 4): (6.5, 237),
    (0, 5): (0, 245.5), (1, 5): (8, 248),
    (0, 6): (0, 253), (1, 6): (11, 255), (2, 6): (24, 259),
    (3, 6): (40, 268), (4, 6): (55, 268), (5, 6): (69, 261),
    (0, 7): (0, 289), (1, 7): (12, 288), (2, 7): (25, 284),
    (3, 7): (39, 283), (4, 7): (51, 278),
}
FACE = {k: BEND(*v) for k, v in FACE.items()}
MOUTH = [(0, 267.5), (8, 266.5), (15.5, 264), (16, 269.5), (8, 274), (0, 275.5)]
_mouth = front("mouth_corner")[0] / 14.4, front("mouth_middle")[1] - 271.5
if abs(_mouth[0] - 1) > 0.01 or abs(_mouth[1]) > 0.5:
    MOUTH = [(x * _mouth[0], y + _mouth[1]) for x, y in MOUTH]
# The 12 lattice points round the eye's 3 x 3 cells, clockwise from the inner top
EYE_RING = [(2, 2), (3, 2), (4, 2), (5, 2), (5, 3), (5, 4), (5, 5), (4, 5), (3, 5), (2, 5),
            (2, 4), (2, 3)]
EYE_ANGLES = np.radians([-135, -105, -75, -45, -15, 15, 45, 75, 105, 135, 165, 195])


def eye_loop(rx, up, down, slant=0.0):
    rx, up, down = rx * EYE_X, up * EYE_Y, down * EYE_Y
    x = rx * np.cos(EYE_ANGLES)
    y = np.sin(EYE_ANGLES)
    y = np.where(y < 0, y * up, y * down) + slant * x
    return [(EYE[0] + a, EYE[1] + b) for a, b in zip(x, y)]


class Half:
    """Collects the x >= 0 half; points are named so neighbours share them."""

    def __init__(self):
        self.names, self.points, self.pinned, self.quads = {}, [], [], []

    def add(self, name, point, pinned):
        if name not in self.names:
            self.names[name] = len(self.points)
            self.points.append(np.asarray(point, float))
            self.pinned.append(pinned)
        return self.names[name]

    def quad(self, *names):
        self.quads.append([self.names[n] for n in names])

    def ring(self, outer, inner, closed=True):
        n = len(outer)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            self.quad(outer[i], outer[j], inner[j], inner[i])


def cast(shape, origin, direction, length=0.6):
    """Outermost surface point along a ray from inside the head."""
    t = np.linspace(0, length, 2400)
    inside = shape(origin + t[:, None] * direction) < 0
    if not inside.any():
        raise ValueError(f"ray from {origin} misses the head")
    return origin + t[len(t) - 1 - inside[::-1].argmax()] * direction


def on_face(shape, x, row):
    return cast(shape, np.array([x * S, (FLOOR - row) * S, 0.0]), np.array([0, 0, 1.0]))


# Half of the 8 x 2 cells under the head that open into the neck, front to back:
# with its mirror image a ring of 20 points, as many as the body's neck has.
NECK_RING = [(0, 3), (1, 3), (2, 3), (3, 3), (4, 3), (4, 2), (4, 1), (3, 1), (2, 1), (1, 1),
             (0, 1)]
NECK = (23, 647, 699)     # half width, back and front column where it meets the head


def neck_points(face):
    w, back, front = NECK
    for n, name in enumerate(NECK_RING):
        a = np.pi * n / 10
        z = (back + front) / 2 + (front - back) / 2 * np.cos(a)
        below = np.array([w * np.sin(a) * S, CENTRE[1], (z - SIDE_Z) * S])
        yield (name[0], NY, name[1]), cast(face, below, np.array([0, -1.0, 0]))


def chin_corners(p, half, face):
    """Where the sculpted chin stands out farthest from the mesh, on its middle line and on the next line of
    points beside it, and how far there, in pixels: a square chin has an edge where the evenly spread cells
    leave no points."""
    found = []
    for i in (0, 1):
        a, b, c = (p[half.names[i, j, k]] for j, k in ((NY - 1, NZ), (NY, NZ), (NY, NZ - 1)))
        t = np.linspace(0, 1, 60)[:, None]
        at = np.array([cast(face, CENTRE, d / np.linalg.norm(d)) for d in a + (c - a) * t - CENTRE])

        def off(q, r):
            t = np.clip(((at - q) @ (r - q)) / ((r - q) @ (r - q)), 0, 1)
            return np.linalg.norm(at - q - t[:, None] * (r - q), axis=1) / S
        found.append((np.minimum(off(a, b), off(b, c)).max(), at[off(a, c).argmax()]))
    return found


def build_half(face, whole, ears, neck=False, leaning=None, chin=()):
    """chin: points that are kept on the chin's edge, from the middle outwards."""
    h = Half()
    for i, point in enumerate(chin):
        h.add((i, NY, NZ), point, True)
    ring_at = dict(zip(EYE_RING, eye_loop(31, 27, 32)))
    listed = {**FACE, **ring_at}
    if neck:
        for name, point in neck_points(face):
            h.add(name, point, True)

    def lattice(i, j, k):
        name = (i, j, k)
        if name in h.names:
            return name
        if k == NZ and (i, j) in listed:
            h.add(name, on_face(face, *listed[i, j]), True)
        else:
            d = np.array([i / NX, 1 - 2 * j / NY, 2 * k / NZ - 1])
            # Spreads the cells more evenly over a ball than plain scaling does
            d = np.tan(d * np.pi / 4)
            h.add(name, cast(face, CENTRE, d / np.linalg.norm(d)), False)
        return name

    # Cells of the ear block: rows 3-6, between depth 1 and 3
    ear_cell = lambda j, k: 3 <= j < 6 and 1 <= k < 3
    eye_cell = lambda i, j: 2 <= i < 5 and 2 <= j < 5
    mouth_cell = lambda i, j: i < 2 and j == 6
    for i in range(NX):
        for j in range(NY):
            if not eye_cell(i, j) and not mouth_cell(i, j):
                h.quad(*(lattice(a, b, NZ) for a, b in
                         ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))))
            h.quad(*(lattice(a, b, 0) for a, b in
                     ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))))
        for k in range(NZ):
            h.quad(*(lattice(a, 0, c) for a, c in
                     ((i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k))))
            if not (neck and i < 4 and 1 <= k < 3):
                h.quad(*(lattice(a, NY, c) for a, c in
                         ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))))
    for j in range(NY):
        for k in range(NZ):
            if not ear_cell(j, k):
                h.quad(*(lattice(NX, b, c) for b, c in
                         ((j, k), (j, k + 1), (j + 1, k + 1), (j + 1, k))))

    # Eye: rim of the socket -> edge of the eye -> 3 x 3 cells of eye surface
    rim = [(i, j, NZ) for i, j in EYE_RING][::-1]
    lid = [("lid", n) for n in range(12)][::-1]
    for n, p in enumerate(eye_loop(23.5, 21, 21.5, 0.10)):
        h.add(("lid", n), on_face(face, *p), True)
    h.ring(rim, lid)
    grid = {(0, 0): 0, (1, 0): 1, (2, 0): 2, (3, 0): 3, (3, 1): 4, (3, 2): 5, (3, 3): 6,
            (2, 3): 7, (1, 3): 8, (0, 3): 9, (0, 2): 10, (0, 1): 11}
    eye = {c: ("lid", n) for c, n in grid.items()}
    for a in (1, 2):
        for b in (1, 2):
            eye[a, b] = ("eye", a, b)
            h.add(eye[a, b], on_face(face, EYE[0] + (a - 1.5) * 16 * EYE_X, EYE[1] + (b - 1.5) * 15 * EYE_Y), True)
    for a in range(3):
        for b in range(3):
            h.quad(eye[a, b], eye[a, b + 1], eye[a + 1, b + 1], eye[a + 1, b])

    # Mouth: half loops from the upper middle round the corner to the lower middle
    around = [(0, 6), (1, 6), (2, 6), (2, 7), (1, 7), (0, 7)]
    lips = [("lip", n) for n in range(6)]
    for name, p in zip(lips, MOUTH):
        h.add(name, on_face(face, *p), True)
    h.ring([(i, j, NZ) for i, j in around][::-1], lips[::-1], closed=False)
    h.quad(lips[0], lips[5], lips[4], lips[1])
    h.quad(lips[1], lips[4], lips[3], lips[2])

    add_ear(h, face, whole, ears, leaning)
    h.edged = len(chin) > 0
    if h.edged:                 # the two faces beside the tip are cut from it, up to the lips' side
        front = [h.names[n] for n in ((0, NY - 1, NZ), (0, NY, NZ), (1, NY, NZ), (1, NY - 1, NZ))]
        h.quads[h.quads.index(front)] = front[1:] + front[:1]
    return h


# The lattice points round the ear block, as (row, depth)
EAR_CELLS = [(3, 1), (3, 2), (3, 3), (4, 3), (5, 3), (6, 3), (6, 2), (6, 1), (5, 1), (4, 1)]


def add_ear(h, face, whole, e, leaning):
    """Foot on the head -> rim -> inner edge -> 2 x 3 cells of hollow.

    leaning: for an ear that is turned far, whose front is buried in the cheek.
    Its points are then looked up from outside, straight onto the ear, and its
    foot follows the rim: `leaning` = how many pixels outside it at the back and
    top, at the lobe, and in front (as seen from the side)."""
    turn = sdf.rotation(e["tilt"], e["yaw"], e["roll"])
    at = np.array([e["x"] * S, (FLOOR - e["y"]) * S, (e["z"] - SIDE_Z) * S])
    solid = ear(e, hollow=False)
    place = lambda out, up, fwd: at + turn @ np.array([out, up, fwd])

    def seen(out, up, fwd):
        if leaning is None:
            return project(whole, place(out, up, fwd)[None])[0]
        start = place(40 * S, up, fwd)
        t = np.linspace(0, 80, 1600)[:, None] * S
        line = start - t * turn[:, 0]
        return line[(whole(line) < 0).argmax()]

    cells = EAR_CELLS
    # Same order as seen from outside: up is a smaller row, forward a larger k
    angles = [np.arctan2((4.5 - j) / 1.5 * 0.9 - 0.12, (k - 2) * 0.72) for j, k in cells]
    foot, rim, inner = [], [], []
    for n, ((j, k), a) in enumerate(zip(cells, angles)):
        up, fwd = np.sin(a), np.cos(a)
        t = np.linspace(0, 45, 900) * S
        line = np.array([place(0, r * up, r * fwd) for r in t])
        reach = t[(solid(line) < 0).nonzero()[0].max()]
        # In front the ear melts into the cheek, so its foot reaches beyond the
        # rim; behind it stands off the head, and the foot sits deep in the fold
        size = 0.50 + 0.15 * abs(up) + 0.80 * min(max(fwd + 0.3, 0), 1)
        name = (NX, j, k)
        start = place(-5 * S, reach * size * up, reach * size * fwd)
        rim.append(("ear", n))
        edge = place(0, reach * up, reach * fwd)
        buried = leaning is not None and face(edge[None])[0] < 2 * S
        h.add(rim[-1], seen(0, reach * up, reach * fwd) if buried else project(whole, edge[None])[0], True)
        if leaning is not None:
            r = h.points[h.names[rim[-1]]]
            away = (r - at) * (0, 1, 1)
            w = np.clip((fwd + 0.3) / 0.6, 0, 1)
            low = np.clip(-up, 0, 1) * (1 - w)
            out = np.dot(leaning, (1 - w - low, low, w))
            start = r + away / np.linalg.norm(away) * out * S
        h.points[h.names[name]], h.pinned[h.names[name]] = project(face, start[None])[0], True
        foot.append(name)
        inner.append(("concha", n))
        h.add(inner[-1], seen(5 * S, reach * 0.74 * up, reach * 0.74 * fwd), True)
    h.ring(foot, rim)
    h.ring(rim, inner)
    for n, up in enumerate((6, -8)):
        h.add(("bowl", n), seen(1 * S, up * S, 2 * S), True)
    g = {c: inner[n] for n, c in enumerate(cells)}
    g[4, 2], g[5, 2] = ("bowl", 0), ("bowl", 1)
    for j in range(3, 6):
        for k in (1, 2):
            h.quad(g[j, k], g[j, k + 1], g[j + 1, k + 1], g[j + 1, k])


def project(shape, p, steps=12):
    for _ in range(steps):
        g = shape.gradient(p)
        p = p - shape(p)[:, None] * g / np.maximum((g * g).sum(1), 1e-12)[:, None]
    return p


def mirror(h):
    """Whole head from the half; points on the middle are shared."""
    p, pinned, q = np.array(h.points), np.array(h.pinned), np.array(h.quads)
    middle = np.array([(isinstance(n[0], int) and n[0] == 0) or n in (("lip", 0), ("lip", 5))
                       for n in h.names])
    p[middle, 0] = 0
    other = np.arange(len(p))
    other[~middle] = len(p) + np.arange((~middle).sum())
    twin = np.concatenate([other, np.nonzero(~middle)[0]])
    left = other[q][:, ::-1]
    if h.edged:                 # cut in two the way the right half is
        left = np.roll(left, 1, axis=1)
    return (np.concatenate([p, p[~middle] * (-1, 1, 1)]),
            np.concatenate([pinned, pinned[~middle]]),
            np.concatenate([q, left]), twin)


def symmetric(p, twin):
    return (p + p[twin] * (-1, 1, 1)) / 2


def wrap(p, pinned, quads, twin, whole, rounds=60, hold=()):
    """Even out the free points along the surface, then balance the flat faces
    so they lie half outside and half inside it instead of cutting corners.
    hold: points the balancing leaves alone."""
    hold = list(hold)
    ends = np.concatenate([quads[:, [i, (i + 1) % 4]] for i in range(4)])
    degree = np.bincount(ends[:, 0], minlength=len(p))[:, None]
    free = ~pinned
    for _ in range(rounds):
        near = np.zeros_like(p)
        np.add.at(near, ends[:, 0], p[ends[:, 1]])
        p[free] = project(whole, ((p + near / degree) / 2)[free], 3)
        p = symmetric(p, twin)
    for _ in range(12):
        corners = p[quads]
        # Face middle and the four edge middles, credited to nearby corners
        gap = np.zeros(len(p))
        hits = np.zeros(len(p))
        d = whole(corners.mean(1))
        np.add.at(gap, quads, d[:, None])
        np.add.at(hits, quads, 1)
        for i in range(4):
            j = (i + 1) % 4
            d = whole((corners[:, i] + corners[:, j]) / 2)
            for c in (i, j):
                np.add.at(gap, quads[:, c], d)
                np.add.at(hits, quads[:, c], 1)
        g = whole.gradient(p)
        g /= np.linalg.norm(g, axis=1)[:, None]
        push = np.clip(-gap / hits, -1.0 * S, 1.0 * S)
        push[hold] = 0
        p = symmetric(p + 0.5 * push[:, None] * g, twin)
        # Never drift more than 1.5 pixels off the sculpture
        far = np.abs(whole(p)) > 1.5 * S
        p[far] = project(whole, p[far], 1)
    return p


def spread_below(p, half, twin, face):
    """Lay the cells between the ears and the middle of the underside out again,
    evenly along the head. Smoothing alone crowds them against a low ear lobe."""
    p, pinned = p.copy(), half.pinned
    chain = [(NX, 6), (NX, 7), (NX, 8), (5, 8), (4, 8), (3, 8), (2, 8)]
    # With a neck the rearmost cells lie behind it, on the back of the head: leave them
    necked = (0, NY, 2) not in half.names
    for k in range(1 if necked else 0, NZ):
        ids = [half.names[i, j, k] for i, j in chain if (i, j, k) in half.names]
        # Down to the neck's opening, if there is one
        stop = [n for n, i in enumerate(ids) if n > 2 and pinned[i]]
        ids = ids[:stop[0] + 1] if stop else ids
        a, b = p[ids[0]], p[ids[-1]]
        for n, i in enumerate(ids[1:-1], 1):
            d = a + (b - a) * n / (len(ids) - 1) - CENTRE
            p[i] = cast(face, CENTRE, d / np.linalg.norm(d))
            p[twin[i]] = p[i] * (-1, 1, 1)
    return p


def untangle(p, half, twin, face, rounds=120):
    """Slide the lattice points round the ear along the head until no triangle
    there is folded over. Changes the mesh only near the ears."""
    names = list(half.names)
    tris = np.array([t for a, b, c, d in half.quads for t in ((a, b, c), (a, c, d))])
    lattice = np.array([isinstance(n[0], int) for n in names])
    # Everything within three cells of the ear's foot, but not the listed face
    # points, the middle line or the ear itself
    near = np.zeros(len(names), bool)
    near[[half.names[NX, j, k] for j, k in EAR_CELLS]] = True
    foot = near.copy()
    for _ in range(3):
        near[tris[near[tris].any(1)]] = True
    middle = np.array([n[0] == 0 for n in names])
    move = np.nonzero(near & lattice & ~middle & (foot | ~np.array(half.pinned)))[0]
    tris = tris[np.isin(tris, move).any(1)]
    head = lattice[tris].all(1)
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    pairs = {}
    for edge, t in zip(map(tuple, e.tolist()), np.tile(np.arange(len(tris)), 3).tolist()):
        pairs.setdefault(edge, []).append(t)
    pairs = np.array([t for t in pairs.values() if len(t) == 2])
    links = np.array([[i, j] for i, j in e.tolist()])
    q = p[:len(names)] / S
    rest = np.linalg.norm(q[links[:, 0]] - q[links[:, 1]], axis=1).mean()

    def energy(q, up):
        """For a stack of point sets at once."""
        a, b, c = (q[:, tris[:, i]] for i in range(3))
        n = np.cross(b - a, c - a)
        area = np.linalg.norm(n, axis=2)
        n = n / np.maximum(area, 1e-9)[..., None]
        turn = (n[:, pairs[:, 0]] * n[:, pairs[:, 1]]).sum(2)
        out = (n[:, head] * up).sum(2)
        length = np.linalg.norm(q[:, links[:, 0]] - q[:, links[:, 1]], axis=2) / rest
        return ((np.maximum(0.1 - turn, 0) ** 2).sum(1) * 2
                + (np.maximum(0.6 - out, 0) ** 2).sum(1) * 2
                + (np.maximum(6 - area, 0) ** 2).sum(1) * 0.02 + (length ** 2).sum(1) * 0.01)

    step, h = 1.0, 0.02
    size = 3 * len(move)
    for _ in range(rounds):
        up = face.gradient(q[tris[head]].mean(1) * S)
        up /= np.linalg.norm(up, axis=1)[:, None]
        trial = np.repeat(q[None], 2 * size, 0)
        r = np.arange(size)
        trial[r, np.repeat(move, 3), np.tile(np.arange(3), len(move))] += h
        trial[r + size, np.repeat(move, 3), np.tile(np.arange(3), len(move))] -= h
        v = energy(trial, up)
        g = ((v[:size] - v[size:]) / (2 * h)).reshape(-1, 3)
        g /= max(np.linalg.norm(g, axis=1).max(), 1e-9)
        now = energy(q[None], up)[0]
        while step > 0.01:
            new = q.copy()
            new[move] = project(face, (q[move] - step * g) * S, 3) / S
            if energy(new[None], up)[0] < now:
                q, step = new, min(step * 1.5, 3.0)
                break
            step /= 2
        else:
            break
    p = p.copy()
    p[:len(names)] = q * S
    side = twin[np.arange(len(names))]
    p[side] = p[:len(names)] * (-1, 1, 1)
    return p


def load_head():
    parts = json.loads((OUT / "skull.json").read_text())["parts"]
    base = skull(np.array(list(parts.values())))
    fitted = json.loads((OUT / "head.json").read_text())
    if fitted.get("chin"):
        base = with_chin(base, fitted["chin"])
    return (with_face(base, fitted["nose"]),
            build_head(fitted["nose"], fitted["ear"], base), fitted["ear"])


def surface_samples(p, tris, n=4):
    """Points spread over every triangle."""
    w = np.array([(a, b, n - a - b) for a in range(n + 1) for b in range(n + 1 - a)]) / n
    return np.einsum("sk,tkc->tsc", w, p[tris]).reshape(-1, 3)


def assess(p, quads, whole, points):
    """All the numbers for one version of the head, and its drawn outlines."""
    mesh = Mesh(p, quads, p, 0)
    tris = mesh.triangles
    topo, geo = checks.topology(tris), checks.geometry(p, tris, whole)
    d = checks.surface_distance(surface_samples(p, tris), whole) / S
    result, edges = compare(mesh, points)
    ok = (not any(topo[k] for k in ("open_edges", "crowded_edges", "inconsistent_edges",
                                    "pinched_vertices"))
          and topo["parts"] == 1 and topo["euler"] == 2
          and not geo["inward_faces"] and not geo["degenerate_faces"])
    return {"ok": ok, "tris": len(tris), "topology": topo, "geometry": geo,
            "asymmetry": asymmetry(mesh), "sculpture": d, "outline": result}, edges


def sharpest(p, quads):
    """Largest angle between two neighbouring triangles (180 = folded flat back)."""
    t = Mesh(p, quads, p, 0).triangles
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    order = np.lexsort(e.T)
    face = np.tile(np.arange(len(t)), 3)[order].reshape(-1, 2)      # closed: two per edge
    return float(np.degrees(np.arccos(np.clip((n[face[:, 0]] * n[face[:, 1]]).sum(1), -1, 1))).max())


def show(name, r):
    print(f"{name} {'PASS' if r['ok'] else 'FAIL'}  {r['tris']} tris")
    print("  ", r["topology"])
    print("  ", {k: round(v, 5) for k, v in r["geometry"].items()})
    print(f"   left/right difference {r['asymmetry'] * 1000:.6f} mm")
    d = r["sculpture"]
    print(f"   distance to the sculpture: avg {d.mean():.2f}  95% {np.percentile(d, 95):.2f}  "
          f"max {d.max():.2f} px (1 px = {S * 1000:.2f} mm)")
    print("   outline error, mesh against picture")
    for (view, kind), (d, q) in r["outline"].items():
        w = q[d.argmax()]
        print(f"     {view:5} {kind:5} avg {d.mean():.2f}  95% {np.percentile(d, 95):.2f}  "
              f"max {d.max():.2f} px at ({w[0]:.0f}, {w[1]:.0f})")


CHIN_OFF = 7.5      # pixels the chin's corner may stand off the mesh before a point is put on it
# The plain ear first; if that folds somewhere, the layout for a leaning ear
LAYOUTS = (None, (5, 8, 4))


def lay_out(neck=False, layouts=LAYOUTS):
    """The best of the ear layouts: points, quads, twins, half head and numbers."""
    face, whole, ears = load_head()
    points = outline.measure_head(picture())
    best = None
    for leaning in layouts:
        chin = ()
        while True:
            half = build_half(face, whole, ears, neck=neck, leaning=leaning, chin=chin)
            p, pinned, quads, twin = mirror(half)
            # In a deep hollow all points would be pushed to the same spot
            both = lambda some: some + [int(twin[i]) for i in some]
            hollow = [i for n, i in half.names.items() if leaning is not None and n[0] in ("concha", "bowl")]
            p = wrap(p, pinned, quads, twin, whole, hold=both(hollow))
            corners = chin_corners(p, half, face)
            print("chin: its edge is " + ", ".join(f"{d:.1f}" for d, _ in corners) + " px off the mesh")
            if chin or corners[0][0] < CHIN_OFF:
                break
            chin = [point for _, point in corners]
        if leaning is not None:
            p = untangle(spread_below(p, half, twin, face), half, twin, face)
        r, edges = assess(p, quads, whole, points)
        bad = r["geometry"]["inward_faces"]
        fold = 0 if neck else sharpest(p, quads)
        if best is None or (bad, fold) < best[0]:
            best = (bad, fold), p, r, edges, leaning, half, quads, twin
        if leaning is None and (r["ok"] or neck and not bad):
            break
    (_, fold), p, r, edges, chosen, half, quads, twin = best
    half.leaning = chosen
    print(f"ear layout {'leaning' if chosen else 'plain'}, sharpest fold {fold:.0f} degrees")
    return p, r, edges, half, quads, twin, whole, points


def main():
    p, r, edges, half, quads, twin, _, _ = lay_out()
    show("template", r)
    write_obj(OUT / "template.obj", Mesh(p, quads, p, 0), None, "head_lowpoly")
    # Stage 5 carries on from here
    np.savez(OUT / "template.npz", p=p, quads=quads, twin=twin,
             ear_rim=[half.names["ear", n] for n in range(10)])
    old = np.load(OUT / "head_overlay.npz")
    np.savez(OUT / "template_overlay.npz", edge_front=edges["front"], edge_side=edges["side"],
             half_width=old["half_width"], guess_side=old["guess_side"])
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
