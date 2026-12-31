"""Smooth, scan-like characters: the engine that turns measured cross-sections into one closed skin.

Units: pixels of the character's picture. x from the middle, y up from the floor, z forward.
A solid is a function points (n, 3) -> distance (negative inside). The sections themselves are
in characters/<id>/shape.py.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

TURN = 96           # directions round a section


def pchip(x, y, q):
    """Through the points without overshooting. y may have several columns."""
    x, y, q = np.asarray(x, float), np.asarray(y, float), np.asarray(q, float)
    flat = y.ndim == 1
    y = y.reshape(len(x), -1)
    h, d = np.diff(x)[:, None], np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    if len(x) > 2:
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        same = d[1:] * d[:-1] > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            m[1:-1] = np.where(same, (w1 + w2) / (w1 / d[:-1] + w2 / d[1:]), 0)
    m[0], m[-1] = d[0], d[-1]
    q = np.clip(q, x[0], x[-1])
    i = np.clip(np.searchsorted(x, q, "right") - 1, 0, len(x) - 2)
    t = ((q - x[i]) / h[i, 0])[..., None]
    out = ((2 * t**3 - 3 * t**2 + 1) * y[i] + (t**3 - 2 * t**2 + t) * h[i] * m[i]
           + (-2 * t**3 + 3 * t**2) * y[i + 1] + (t**3 - t**2) * h[i] * m[i + 1])
    return out[..., 0] if flat else out


def blur(a, sigma, axis, wrap=False):
    if not sigma:
        return a
    n = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    k /= k.sum()
    a = np.moveaxis(a, axis, 0)
    p = np.concatenate([a[-n:], a, a[:n]]) if wrap else np.pad(a, [(n, n)] + [(0, 0)] * (a.ndim - 1), "edge")
    return np.moveaxis(sum(w * p[i:i + len(a)] for i, w in enumerate(k)), 0, axis)


class Sections:
    """A solid from sections stacked along an axis: each a list of (across, forward) from the front
    round one side to the back; the other side is its mirror image unless `whole`."""

    def __init__(self, table, centre, step=0.5, soft=(1.0, 1.0)):
        """table: {height: [(x, z), ...]}, centre: function height -> (x, z) inside every section."""
        heights = np.array(sorted(table), float)
        turn = np.linspace(-np.pi, np.pi, TURN, endpoint=False)
        rows = []
        for y in heights:
            cx, cz = centre(y)
            pts = np.array(table[y], float) - (cx, cz)
            ang = np.arctan2(pts[:, 0], pts[:, 1])
            r = np.hypot(*pts.T)
            if abs(cx) < 1e-9 and pts[:, 0].min() > -1e-9:         # half a section
                ang[-1] = np.pi if abs(pts[-1, 0]) < 1e-9 else ang[-1]
                keep = np.abs(np.sin(ang)) > 1e-6
                ang, r = np.concatenate([ang, -ang[keep]]), np.concatenate([r, r[keep]])
            o = np.argsort(ang)
            ang, r = ang[o], r[o]
            a = np.concatenate([ang[-3:] - 2 * np.pi, ang, ang[:3] + 2 * np.pi])
            rows.append(pchip(a, np.concatenate([r[-3:], r, r[:3]]), turn))
        self.lo, self.hi, self.step, self.centre = heights[0], heights[-1], step, centre
        grid = np.arange(self.lo, self.hi + step, step)
        r = pchip(heights, np.array(rows), grid)
        r = blur(blur(r, soft[0] * TURN / 96, 1, True), soft[1] / step, 0)
        self.r = np.concatenate([r, r[:, :1]], 1)
        c = pchip(heights, np.array([centre(y) for y in heights], float), grid)
        self.c = blur(c, soft[1] / step, 0)

    def __call__(self, p):
        """p: across, along, forward."""
        t = np.clip((p[:, 1] - self.lo) / self.step, 0, len(self.r) - 1.001)
        i = t.astype(int)
        f = t - i
        c = self.c[i] * (1 - f)[:, None] + self.c[i + 1] * f[:, None]
        x, z = p[:, 0] - c[:, 0], p[:, 2] - c[:, 1]
        a = (np.arctan2(x, z) + np.pi) / (2 * np.pi) * TURN
        a = np.clip(a, 0, TURN - 1e-6)
        j = a.astype(int)
        g = a - j
        at = lambda i: self.r[i, j] * (1 - g) + self.r[i, j + 1] * g
        d = np.hypot(x, z) - (at(i) * (1 - f) + at(i + 1) * f)
        past = np.maximum(self.lo - p[:, 1], p[:, 1] - self.hi)
        return np.where(past > 0, np.hypot(np.maximum(d, 0), past) + np.minimum(d, 0) * 0, np.maximum(d, past))


def limb(points, soft=3.0):
    """A bent limb: rows of (x, y, z, half thickness in the picture's plane, half thickness forward).
    The axis lies mostly in the picture's plane."""
    pts = np.array(points, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts[:, :3], axis=0), axis=1))])
    q = np.linspace(0, s[-1], int(s[-1]) + 2)
    v = blur(pchip(s, pts, q), soft, 0)
    axis, r = v[:, :3], v[:, 3:]
    way = np.gradient(axis, axis=0)
    way /= np.linalg.norm(way, axis=1)[:, None]
    side = np.stack([way[:, 1], -way[:, 0], np.zeros(len(way))], 1)
    side /= np.linalg.norm(side, axis=1)[:, None]
    ahead = np.cross(way, side)

    def solid(p):
        out = np.empty(len(p))
        for a in range(0, len(p), 60000):
            w = p[a:a + 60000]
            d2 = ((w[:, None] - axis[None, ::2]) ** 2).sum(-1)
            i = np.clip(d2.argmin(1) * 2, 1, len(axis) - 2)
            u = np.einsum("ij,ij->i", w - axis[i], way[i]) / (q[1] - q[0])
            u = np.clip(u, -1.5, 1.5)
            k = np.clip(i + u, 0, len(axis) - 1.001)
            i = k.astype(int)
            f = (k - i)[:, None]
            c = axis[i] * (1 - f) + axis[i + 1] * f
            rr = r[i] * (1 - f) + r[i + 1] * f
            e = w - c
            x, z, l = np.einsum("ij,ij->i", e, side[i]), np.einsum("ij,ij->i", e, ahead[i]), np.einsum("ij,ij->i", e, way[i])
            g = np.hypot(x / rr[:, 0], z / rr[:, 1])
            rho = np.hypot(x, z)
            d = np.where(g > 1e-6, rho - rho / np.maximum(g, 1e-6), -rr.min(1))
            out[a:a + 60000] = np.where(np.abs(l) > 1e-3, np.hypot(np.maximum(d, 0), l) + np.minimum(d, 0) * (np.abs(l) < 1), d)
        return out
    return solid


def tube(points):
    """Round capsules in a row: rows of (x, y, z, radius)."""
    pts = np.array(points, float)

    def solid(p):
        out = np.full(len(p), np.inf)
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b[:3] - a[:3]
            t = np.clip((p - a[:3]) @ ab / (ab @ ab), 0, 1)
            d = np.linalg.norm(p - a[:3] - t[:, None] * ab, axis=1) - (a[3] + t * (b[3] - a[3]))
            out = np.minimum(out, d)
        return out
    return solid


def ball(c, r, turn=None):
    c, r = np.asarray(c, float), np.broadcast_to(np.asarray(r, float), 3)

    def solid(p):
        q = p - c
        if turn is not None:
            q = q @ turn
        k0, k1 = np.linalg.norm(q / r, axis=1), np.linalg.norm(q / r**2, axis=1)
        return np.where(k1 > 1e-9, k0 * (k0 - 1) / np.maximum(k1, 1e-9), -r.min())
    return solid


def melt(a, b, k):
    """Union with a blend k wide."""
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k / 4


def carve(a, b, k):
    return -melt(-a, b, k)


def grid_of(solid, lo, hi, cell, coarse=8, slope=1.6):
    """Distances on a grid; only the blocks near the surface are worked out in full."""
    lo, n = np.asarray(lo, float), np.ceil((np.asarray(hi, float) - lo) / cell / coarse).astype(int)
    size = n * coarse + 1
    ax = [lo[i] + cell * np.arange(size[i]) for i in range(3)]
    mid = np.stack(np.meshgrid(*[ax[i][coarse // 2::coarse][:n[i]] for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    d = solid(mid)
    value = np.repeat(np.repeat(np.repeat(d.reshape(n), coarse, 0), coarse, 1), coarse, 2).astype(np.float32)
    value = np.pad(value, [(0, 1)] * 3, "edge")
    near = np.argwhere((np.abs(d) < slope * cell * coarse * 0.87 + 1).reshape(n))
    print(f"   grid {size}, {len(near)} of {n.prod()} blocks")
    o = np.arange(coarse + 1)
    local = np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)

    def work(a):
        ijk = (near[a:a + 150, None] * coarse + local[None]).reshape(-1, 3)
        value[tuple(ijk.T)] = solid(lo + ijk * cell)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(work, range(0, len(near), 150)))
    return value, lo


def nets(value, lo, cell):
    """Surface nets: (points, quads), quads counter-clockwise seen from outside."""
    inside = value < 0
    n = np.array(value.shape) - 1
    quads, pts, cells = [], [], []
    for a in range(3):
        u, v = (a + 1) % 3, (a + 2) % 3
        s0, s1 = [slice(None)] * 3, [slice(None)] * 3
        s0[a], s1[a] = slice(None, -1), slice(1, None)
        v0, v1 = value[tuple(s0)], value[tuple(s1)]
        at = np.argwhere(inside[tuple(s0)] != inside[tuple(s1)])
        ok = (at[:, u] > 0) & (at[:, v] > 0) & (at[:, u] < n[u]) & (at[:, v] < n[v])
        at = at[ok]
        f0, f1 = v0[tuple(at.T)], v1[tuple(at.T)]
        q = at.astype(float)
        q[:, a] += f0 / (f0 - f1)
        ring = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            c = at.copy()
            c[:, u] += du
            c[:, v] += dv
            ring.append(np.ravel_multi_index(tuple(c.T), n))
        ring = np.stack(ring, 1)
        flip = f0 >= 0
        ring[flip] = ring[flip][:, ::-1]
        quads.append(ring)
        pts.append(np.repeat(q[:, None], 4, 1))
    keys = np.concatenate(quads)
    used, index = np.unique(keys, return_inverse=True)
    index = index.reshape(-1, 4)
    p = np.zeros((len(used), 3))
    np.add.at(p, index, np.concatenate(pts))
    p /= np.bincount(index.ravel())[:, None]
    return lo + p * cell, index


def normals(solid, p, e=0.15):
    g = np.stack([solid(p + d) - solid(p - d) for d in np.eye(3) * e], 1)
    return g / np.maximum(np.linalg.norm(g, axis=1), 1e-9)[:, None]


def settle(solid, p, steps=3, limit=0.4):
    """Points onto the surface."""
    for _ in range(steps):
        e = 0.1
        g = np.stack([solid(p + d) - solid(p - d) for d in np.eye(3) * e], 1) / (2 * e)
        move = solid(p)[:, None] * g / np.maximum((g * g).sum(1), 0.2)[:, None]
        l = np.linalg.norm(move, axis=1)[:, None]
        p = p - move * np.minimum(1, limit / np.maximum(l, 1e-9))
    return p


def tris_of(q):
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def unpinch(p, t):
    """Where two sheets touch along an edge (four triangles on it), each gets points of its own: (p, t)."""
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1).astype(np.int64)
    k, c = np.unique(e[:, 0] * len(p) + e[:, 1], return_counts=True)
    bad, t, more = k[c > 2], t.copy(), []
    for v in np.unique(np.concatenate([bad // len(p), bad % len(p)])):
        faces = np.nonzero((t == v).any(1))[0]
        fan = {f: f for f in faces}

        def root(f):
            while fan[f] != f:
                f = fan[f]
            return f
        for o in np.unique(t[faces]):
            both = faces[(t[faces] == o).any(1)]
            if o != v and len(both) == 2:
                fan[root(both[0])] = root(both[1])
        fans = {}
        for f in faces:
            fans.setdefault(root(f), []).append(f)
        for own in list(fans.values())[1:]:
            t[own] = np.where(t[own] == v, len(p) + len(more), t[own])
            more.append(p[v])
    return (np.concatenate([p, more]) if more else p), t


def vertex_normals(p, t):
    f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n = np.stack([sum(np.bincount(t[:, i], f[:, k], len(p)) for i in range(3)) for k in range(3)], 1)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def view(p, t, colour, eye, box, size, light=None, back=(97, 204, 203)):
    """A quick picture: orthographic, eye = "front" / "side" / "back" / degrees; box = (u0, v0, u1, v1).
    colour: per point (n, 3) 0-255, or None for clay. Returns the picture and which triangle is where."""
    turn = {"front": 0, "side": -90, "back": 180}.get(eye, eye)      # side: she faces right
    a = np.radians(turn)
    right, ahead = np.array([np.cos(a), 0, -np.sin(a)]), np.array([np.sin(a), 0, np.cos(a)])
    u, v, d = p @ right, p[:, 1], p @ ahead
    k = size / (box[3] - box[1])
    w, h = int(round((box[2] - box[0]) * k)), size
    x, y = (u - box[0]) * k, (box[3] - v) * k
    n = vertex_normals(p, t)
    l = np.array(light if light is not None else (-0.35, 0.55, 0.75))
    l = l / np.linalg.norm(l)
    lit = n[:, :1] * right[None] * 0 + (np.stack([n @ right, n[:, 1], n @ ahead], 1) @ l)[:, None]
    shade = 0.45 + 0.6 * np.clip(lit, 0, 1) + 0.1 * np.clip(-lit, 0, 1)
    c = (np.full((len(p), 3), 200.) if colour is None else colour) * (shade if light is not False else 1)
    img = np.empty((h, w, 3))
    img[:] = back
    deep, which = np.full((h, w), -np.inf), np.full((h, w), -1)
    raster(np.stack([x, y], 1), d, t, deep, which, lambda i, b, yy, xx: img.__setitem__((yy, xx), (c[t[i]] * b[..., None]).sum(1)))
    return np.clip(img, 0, 255).astype(np.uint8), which


def raster(xy, depth, t, deep, which, paint=None, keep=None):
    """Nearest triangles into `deep` (largest wins) and `which`; paint(i, barycentric, rows, columns).
    keep(i, barycentric): which pixels of a triangle are not see-through."""
    h, w = deep.shape
    a, b, c = (xy[t[:, i]] for i in range(3))
    lo = np.floor(np.minimum(np.minimum(a, b), c) - 0.5).astype(int)
    hi = np.ceil(np.maximum(np.maximum(a, b), c) - 0.5).astype(int)
    lo, hi = np.maximum(lo, 0), np.minimum(hi, (w - 1, h - 1))
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    ok = (hi >= lo).all(1) & (np.abs(area) > 1e-9)
    span = (hi - lo + 1)
    todo = np.nonzero(ok)[0]
    many = span[todo].prod(1)
    todo = todo[np.argsort(many)]
    i = 0
    while i < len(todo):
        m = span[todo[i:i + 200000]].prod(1)
        n = max(1, int(np.searchsorted(np.cumsum(m), 4_000_000)))
        s = todo[i:i + n]
        i += n
        cnt = span[s].prod(1)
        r = np.repeat(np.arange(len(s)), cnt)
        o = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        sw = span[s][r, 0]
        xx, yy = lo[s][r, 0] + o % sw, lo[s][r, 1] + o // sw
        q = s[r]
        px, py = xx + 0.5, yy + 0.5
        f = lambda A, B: (B[q, 0] - A[q, 0]) * (py - A[q, 1]) - (B[q, 1] - A[q, 1]) * (px - A[q, 0])
        w0, w1, w2 = f(b, c) / area[q], f(c, a) / area[q], f(a, b) / area[q]
        g = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        q, xx, yy = q[g], xx[g], yy[g]
        bc = np.stack([w0[g], w1[g], w2[g]], 1)
        if keep:
            g = keep(q, bc)
            q, xx, yy, bc = q[g], xx[g], yy[g], bc[g]
        z = (depth[t[q]] * bc).sum(1)
        order = np.argsort(z, kind="stable")
        q, xx, yy, bc, z = q[order], xx[order], yy[order], bc[order], z[order]
        last = np.full(h * w, -1)
        last[yy * w + xx] = np.arange(len(q))
        k = last[last >= 0]
        k = k[z[k] > deep[yy[k], xx[k]]]
        deep[yy[k], xx[k]], which[yy[k], xx[k]] = z[k], q[k]
        if paint:
            paint(q[k], bc[k], yy[k], xx[k])


def save_png(path, a):
    from PySide6.QtGui import QImage
    a = np.ascontiguousarray(a)
    f = QImage.Format.Format_RGB888 if a.shape[2] == 3 else QImage.Format.Format_RGBA8888
    QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * a.shape[2], f).save(str(path))


def load_image(path):
    from PySide6.QtGui import QImage
    i = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB888)
    return np.frombuffer(i.constBits(), np.uint8).reshape(i.height(), i.bytesPerLine())[:, :i.width() * 3].reshape(i.height(), i.width(), 3).copy()
