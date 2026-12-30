"""The forms and the garment's edges on the chest and the shoulders, after body.py has laid its slices.

An oval slice knows how wide and how deep the chest is, not what lies on it. body.json of a character may
say more, all in pixels of its own picture (x from the middle, row):

  "rows": [row, ...]        slices the torso must have there instead of the one at the chest mark
  "relief": {"front": {"x": [...], "y": [...], "add": [[...], ...]}, "back": ...}
                            how far the skin stands out of the oval, a row of numbers for every y; and with
                            "drop" of the same form, how far down the slices lie there, to follow a fold
  "lines": [[[x, row], ...], ...]   edges laid into the front of the torso, such as the collarbones
  "garment": true           the vest's neckline and armholes are measured in the picture and cut into
                            the skin, instead of colouring whole bands of faces; and a slice of the legs lies
                            on the hem of the shorts

The outline of the shoulder is put on the drawn one as well.
"""
import numpy as np

import subject
from subject import CROWN, DATA, FRONT_X, OUT, front, to_frame

SNAP = 0.4          # a corner this near to an edge that is laid in (share of its side) moves onto it
RUN = 0.01          # the narrowest strap, share of the height


# ------------------------------------------------------------------ the garment in the picture

def _likeness(view):
    """Where the picture has the colour of the garment rather than that of the skin, and where the figure is."""
    a = np.load(OUT / f"{view}.npy").astype(float)
    p = DATA["points"]
    f = np.load(OUT / "front.npy").astype(float)
    zero = DATA["views"]["front"]["zero"]
    waist = np.mean([p["waist"][k][1] for k in ("left", "right")])

    def look(y):
        c = np.median(f[int(y) - 2:int(y) + 3, int(zero) - 2:int(zero) + 3].reshape(-1, 3), 0)
        return c / c.sum()
    skin = look((p["crown"]["middle"][1] + p["brow_inner"]["left"][1]) / 2)
    suit = look((p["chest"]["middle"][1] + waist) / 2)
    hue = a / np.maximum(a.sum(2, keepdims=True), 1)
    on = np.abs(a - np.median(a[:8].reshape(-1, 3), 0)).max(2) > 60
    return ((hue - skin) @ (suit - skin)) / ((suit - skin) @ (suit - skin)) > 0.5, on


def garment():
    """The neckline (front, back) and the armhole as lines (x, row) in the picture's pixels, and the armhole's
    lowest row; None without straps."""
    like, on = _likeness("front")
    p, zero = DATA["points"], DATA["views"]["front"]["zero"]
    tall = p["sole"]["middle"][1] - p["crown"]["middle"][1]
    pit = np.mean([p["armpit"][k][1] for k in ("left", "right")])
    neck, hole = [], []
    for y in range(int(p["neck"]["middle"][1]), int(pit + 0.06 * tall)):
        edges = []
        for side in (-1, 1):
            x = (zero + side * (np.arange(int(0.13 * tall)) + 0.5)).astype(int)
            own = np.cumprod(on[y, x]).astype(bool)
            v = np.diff(np.concatenate([[0], (like[y, x] & own).astype(int), [0]]))
            runs = [(a, b) for a, b in zip(np.nonzero(v == 1)[0], np.nonzero(v == -1)[0]) if b - a > RUN * tall]
            if runs:
                edges.append((runs[0][0], runs[0][1], own.sum()))
        if len(edges) == 2:
            a, b, wide = np.mean(edges, 0)
            if b < wide - 2 and (not hole or b < hole[-1][0] + 6):
                hole.append((b, y + 0.5))
            if a > 1 and (not neck or neck[-1][0] > 1):
                neck.append((a, y + 0.5))
            elif neck and neck[-1][0] > 1:
                neck.append((0.0, y + 0.5))
    if len(neck) < 0.02 * tall or len(hole) < 0.04 * tall:
        return None
    even = lambda q: np.stack([np.convolve(np.pad(q[:, 0], 2, "edge"), np.ones(5) / 5, "valid"), q[:, 1]], 1)
    neck, hole = np.array(neck), np.array(hole)
    # At the top of the strap the outline cuts both short: they only close and open downwards
    neck[:, 0] = np.maximum.accumulate(neck[::-1, 0])[::-1]
    hole[:, 0] = np.minimum.accumulate(hole[::-1, 0])[::-1]
    neck, hole = np.concatenate([even(neck[:-1]), neck[-1:]]), even(hole)

    # The back of the neckline: where the garment starts at the back's edge in the side view
    like, on = _likeness("side")
    v = DATA["views"]["side"]
    k = tall / (p["sole"]["side"][1] - p["crown"]["side"][1])
    left, _, right, _ = v["measure"]["box"]
    start = None
    for y in range(int(p["neck"]["side"][1]), int(p["shoulder"]["side"][1])):
        x = np.nonzero(on[y, int(left):int(right) + 1])[0] + int(left)
        x = x[-9:-3] if v.get("facing", 1) < 0 else x[3:9]
        start = (start if start is not None else y) if like[y, x].mean() > 0.6 else None
    # ... and the bottom of the armhole, below the shoulder
    x, y = int(p["shoulder"]["side"][0]), int(p["crown"]["side"][1] + (pit - p["crown"]["middle"][1]) / k)
    low = next((v for v in range(y, y + int(0.08 * tall)) if like[v:v + 4, x - 2:x + 3].all()), y)
    low = max(p["crown"]["middle"][1] + (low - p["crown"]["side"][1]) * k, hole[-1, 1])
    behind = neck[0, 1] if start is None else p["crown"]["middle"][1] + (start - p["crown"]["side"][1]) * k
    top = neck[0]
    back = np.array([(top[0], top[1]), (0.6 * top[0], max(behind, top[1])), (0, max(behind, top[1]))])
    return {"neck": neck, "back": back, "hole": hole, "low": low}


def hem():
    """The hem of the shorts in the common frame: (rows(x, z), its mean row), or None without one. It is read
    between the crotch and the knee, column by column in the front and the side view."""
    p, edges = DATA["points"], []
    for view, spot in (("front", "middle"), ("side", "side")):
        like, on = _likeness(view)
        y0, y1 = int(p["crotch"][spot][1]), int(np.mean([v[1] for n, v in p["knee"].items() if (n == "side") == (view == "side")]))
        band = slice(y0, y1)
        found = []
        for c in np.nonzero(on[band].any(0))[0]:
            worn, bare = like[band, c] & on[band, c], on[band, c] & ~like[band, c]
            n = int(worn.sum())
            # Garment from the top without a gap, then skin: not the columns where the leg's outline ends it
            if n > 2 and worn[:n].all() and bare[n:n + 6].sum() > 3:
                found.append((c, y0 + n))
        if len(found) < 10:
            return None
        q = np.array(found, float)
        q = q[np.abs(q[:, 1] - np.median(q[:, 1])) < 0.02 * (p["sole"][spot][1] - p["crown"][spot][1])]
        if view == "front":
            q[:, 0] = DATA["views"]["front"]["zero"] + np.abs(q[:, 0] - DATA["views"]["front"]["zero"])
        q = to_frame(view, q)
        # The middle of the columns' rows in ten strips, so that a seam or a shadow does not count
        strips = [v for v in np.array_split(q[np.argsort(q[:, 0], kind="stable")], 10) if len(v)]
        edges.append(np.array([np.median(v, 0) for v in strips]))
    ahead, side = edges
    rows = lambda x, z: (np.interp(np.abs(x - FRONT_X) + FRONT_X, ahead[:, 0], ahead[:, 1])
                         + np.interp(z, side[:, 0], side[:, 1]) - side[-1, 1])
    return rows, float(ahead[:, 1].mean())


def beside(line, q):
    """Signed distance of points from a line that runs downwards: > 0 on the side of larger x."""
    a, d = line[:-1], np.diff(line, axis=0)
    t = np.clip(((q[:, None] - a) * d).sum(2) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    off = q[:, None] - a - t[..., None] * d
    far = np.linalg.norm(off, axis=2)
    i = far.argmin(1)
    rows = np.arange(len(q))
    # Where two pieces meet, the piece the point is more square to tells the side
    cross = off[..., 0] * d[None, :, 1] - off[..., 1] * d[None, :, 0]
    near = far < far[rows, i][:, None] + 1e-6
    square = np.where(near, np.abs(cross) / np.maximum(np.linalg.norm(d, axis=1), 1e-9), -1)
    return np.where(cross[rows, square.argmax(1)] >= 0, 1, -1) * far[rows, i]


# ------------------------------------------------------------------ the right half of the body

class Half:
    """The right half of a Skin in picture pixels (x from the middle, row, forwards); written back mirrored."""
    def __init__(self, skin):
        self.skin, self.k = skin, subject._k
        p = np.array(skin.p)
        self.p = [np.array([x / self.k, (y - CROWN) / self.k + subject._crown, (z - subject.SIDE_Z) / self.k]) for x, y, z in p]
        self.faces = [i for i, f in enumerate(skin.faces) if all(p[k, 0] > -1e-6 for k in f)]
        self.twin = {}
        for i, q in enumerate(p):
            if q[0] > -1e-6:
                j = int(np.abs(p - q * (-1, 1, 1)).sum(1).argmin())
                self.twin[i] = j
        self.pair = {}
        find = {frozenset(f): i for i, f in enumerate(skin.faces)}
        for i in self.faces:
            self.pair[i] = find[frozenset(self.twin[k] for k in skin.faces[i])]

    def write(self):
        s = self.skin
        back = lambda q: (q[0] * self.k, (q[1] - subject._crown) * self.k + CROWN, q[2] * self.k + subject.SIDE_Z)
        for i, j in self.twin.items():
            x, y, z = map(float, back(self.p[i]))
            s.p[i], s.p[j] = (x, y, z), (-x if i != j else x, y, z)
        for i in self.faces:
            s.faces[self.pair[i]] = [self.twin[k] for k in s.faces[i]][::-1]

    def point(self, q):
        """A new corner and its twin."""
        s = self.skin
        i = len(self.p)
        self.p.append(np.array(q, float))
        s.p.append((0, 0, 0))
        self.twin[i] = i
        if q[0] > 1e-6:
            self.p.append(np.array(q, float) * (-1, 1, 1))
            s.p.append((0, 0, 0))
            self.twin[i] = i + 1
        return i

    def face(self, f, part):
        s = self.skin
        s.faces.append(f)
        s.part.append(part)
        s.faces.append([self.twin[k] for k in f][::-1])
        s.part.append(part)
        self.faces.append(len(s.faces) - 2)
        self.pair[len(s.faces) - 2] = len(s.faces) - 1

    def torso(self):
        return [i for i in self.faces if self.skin.part[i] == "torso"]

    def cut(self, value, held, use=lambda f: True, beyond=()):
        """Lay the line where value(points) = 0 into the torso's faces. held: corners that stay where they are.
        beyond: corners it leaves on its far side. Returns the value of every corner."""
        s = self.skin
        g = dict(enumerate(value(np.array(self.p))))
        for i in beyond:                # these lie on the far side of the line, or on it
            g[i] = max(g[i], 0.0)
        some = [i for i in self.torso() if use(s.faces[i])]
        # A side between a face that is cut and one that is not stays whole
        whole = {frozenset(e) for i in set(self.faces) - set(some) for e in zip(s.faces[i], s.faces[i][1:] + s.faces[i][:1])}
        near = {}
        for i in some:
            f = s.faces[i]
            for a, b in zip(f, f[1:] + f[:1]):
                near.setdefault(a, set()).add(b)
                near.setdefault(b, set()).add(a)
        # Corners close to the line go onto it, along the side that it crosses
        want = []
        for a, others in near.items():
            if a in held:
                continue
            for b in others:
                if g[a] * g[b] < 0:
                    t = g[a] / (g[a] - g[b])
                    if t < SNAP and (self.p[a][0] > 1e-6 or self.p[b][0] < 1e-6):
                        want.append((t, a, b))
        old = [q.copy() for q in self.p]
        for t, a, b in sorted(want):
            if g[a] and g[b]:
                lo, hi = 0.0, 1.0           # the line is no straight one: find it on the side
                for _ in range(24):
                    t = (lo + hi) / 2
                    lo, hi = (t, hi) if value((old[a] + (old[b] - old[a]) * t)[None])[0] * g[a] > 0 else (lo, t)
                self.p[a], g[a] = old[a] + (old[b] - old[a]) * lo, 0.0
        new = {}

        def between(a, b):
            key = (min(a, b), max(a, b))
            if key not in new:
                u, w = key
                lo, hi = 0.0, 1.0
                for _ in range(24):
                    t = (lo + hi) / 2
                    lo, hi = (t, hi) if value((self.p[u] + (self.p[w] - self.p[u]) * t)[None])[0] * g[u] > 0 else (lo, t)
                q = self.p[u] + (self.p[w] - self.p[u]) * lo
                new[key] = self.point(q)
                g[new[key]] = 0.0
                if self.twin[new[key]] != new[key]:
                    g[self.twin[new[key]]] = 0.0
            return new[key]
        for i in some:
            f, ring = s.faces[i], []
            for a, b in zip(f, f[1:] + f[:1]):
                ring.append(a)
                if g[a] * g[b] < 0 and frozenset((a, b)) not in whole:
                    ring.append(between(a, b))
            on = [n for n, a in enumerate(ring) if g[a] == 0]
            if len(on) != 2 or (on[1] - on[0]) in (1, len(ring) - 1):
                s.faces[i] = ring           # the line ends here
                continue
            one, two = ring[on[0]:on[1] + 1], ring[on[1]:] + ring[:on[0] + 1]
            s.faces[i] = one
            self.face(two, s.part[i])
        return g

    def follow(self, value, g, far):
        """Where the line bends between two of its corners, one more corner in the middle of them."""
        s = self.skin
        for _ in range(2):
            sides = {}
            for i in self.torso():
                f = s.faces[i]
                for a, b in zip(f, f[1:] + f[:1]):
                    if g.get(a, 1) == 0 and g.get(b, 1) == 0:
                        sides.setdefault((min(a, b), max(a, b)), []).append(i)
            for (a, b), faces in sides.items():
                if len(faces) != 2:
                    continue
                mid, way = (self.p[a] + self.p[b]) / 2, self.p[b] - self.p[a]
                off = value(mid[None])[0]
                if abs(off) < far:
                    continue
                # Off the side at right angles, on the face that it goes into
                q = min((mid + off * t for t in _normals(way)), key=lambda q: abs(value(q[None])[0]))
                q[2] = self.depth(faces, q, mid[2])
                n = self.point(q)
                g[n] = g[self.twin[n]] = 0
                for i in faces:
                    f = s.faces[i]
                    k = next(k for k in range(len(f)) if {f[k], f[(k + 1) % len(f)]} == {a, b})
                    s.faces[i] = f[:k + 1] + [n] + f[k + 1:]

    def depth(self, faces, q, other):
        """How far forward the skin is at a place in the front view."""
        for i in faces:
            f = self.skin.faces[i]
            for n in range(1, len(f) - 1):
                a, b, c = (self.p[f[k]] for k in (0, n, n + 1))
                m = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
                if abs(np.linalg.det(m)) < 1e-6:
                    continue
                u, v = np.linalg.solve(m, q[:2] - a[:2])
                if min(u, v, 1 - u - v) > -0.02:
                    return a[2] + u * (b - a)[2] + v * (c - a)[2]
        return other

    def tidy(self):
        """Five corners become a four-sided face and a triangle."""
        s = self.skin
        for i in list(self.torso()):
            f = s.faces[i]
            while len(f) > 4:
                p = np.array([self.p[k] for k in f])
                n = len(f)

                def worst(k):               # the smallest angle of the corner that is cut off
                    q = p[[k - 1, k, (k + 1) % n]]
                    e = [q[1] - q[0], q[2] - q[1], q[0] - q[2]]
                    e = [v / max(np.linalg.norm(v), 1e-9) for v in e]
                    return max(-e[0] @ e[1], -e[1] @ e[2], -e[2] @ e[0])
                k = min(range(n), key=worst)
                self.face([f[k - 1], f[k], f[(k + 1) % n]], s.part[i])
                f = [f[j] for j in range(n) if j != k]
            s.faces[i] = f


def _normals(way):
    n = np.array([way[1], -way[0], 0]) / max(np.hypot(way[0], way[1]), 1e-9)
    return n, -n


# ------------------------------------------------------------------ the steps

def table(t, x, y):
    """A relief table read at points; nothing outside of it."""
    xs, ys, v = np.array(t["x"], float), np.array(t["y"], float), np.array(t["add"], float)
    along = np.stack([np.interp(x, xs, row, right=0) for row in v], 1)
    i = np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2)
    u = (y - ys[i]) / (ys[i + 1] - ys[i])
    n = np.arange(len(x))
    return np.where((u < 0) | (u > 1), 0, along[n, i] * (1 - u) + along[n, i + 1] * u)


def drawn(m, tops, lows):
    """The rows at which the picture has the shoulder's outline, for the corners that lie on it."""
    _, on = _likeness("front")
    zero, k = DATA["views"]["front"]["zero"], subject._k
    neck = int(DATA["points"]["neck"]["middle"][1])
    column = lambda x: np.mean([neck + np.argmax(on[neck:, int(zero + s * x)]) for s in (-1, 1)])
    reach = np.arange(0.3 * front("shoulder")[0] / k, 1.5 * front("shoulder")[0] / k)
    top = np.convolve(np.pad([column(x) for x in reach], 3, "edge"), np.ones(7) / 7, "valid")
    for i, x in tops:
        yield i, (np.interp(x / k, reach + 0.5, top) - subject._crown) * k + CROWN
    for i, x in lows:
        if x > front("shoulder")[0]:
            yield i, np.interp(x, m["arm"][:, 0], m["arm"][:, 2])


def shape(skin, m, spec, rings, slices):
    """rings: the torso's slices, twenty corners each, from the front over +x; slices: the arm's slices on the right
    from the armhole outwards, eight corners each, front-up first."""
    k = subject._k
    p = np.array(skin.p)
    tops = [(r[1], p[r[1], 0]) for r in slices]
    lows = [(r[5], p[r[5], 0]) for r in slices[1:]]
    half = Half(skin)
    for i, row in drawn(m, tops, lows):
        move = (row - p[i, 1]) / k
        half.p[i][1] += move
        # Its neighbours on the slice follow a little, or the outline would be a ridge
        ring = next(r for r in slices if i in r)
        n = ring.index(i)
        for j in (ring[n - 1], ring[(n + 1) % 8]):
            half.p[j][1] += 0.6 * move
    q = np.array(half.p)
    side = q.copy()
    own = sorted({i for f in half.faces if skin.part[f] in ("torso", "arm") for i in skin.faces[f]})
    middle = np.array([middle_at(half, rings, w) for w in side])
    edge = np.array([q[r[1]] for r in slices])      # the arm's axis: the middle of its slices
    axis = np.interp(side[:, 0], edge[:, 0], edge[:, 2])
    out = side[:, 0] > edge[0, 0]
    ahead = side[:, 2] - np.where(out, axis, middle)
    for name, sign in (("front", 1), ("back", -1)):
        if name in spec.get("relief", {}):
            add = table(spec["relief"][name], side[:, 0], side[:, 1])
            # The side view shows what stands out the most: that place keeps its depth on every slice
            most = [max(sign * side[i, 2] + a * add[i] for i in r[:len(r) // 2 + 1]) for r in rings for a in (0, 1)]
            order = np.argsort([side[r[0], 1] for r in rings])
            rest = np.interp(side[:, 1], side[[rings[n][0] for n in order], 1], (np.array(most[::2]) - most[1::2])[order])
            add = add + np.where(out, 0, rest)
            for i in own:
                # Nothing on the outline itself, all of it where the skin looks to the front
                half.p[i][2] += sign * add[i] * np.clip(sign * ahead[i] / 8, 0, 1)
            if "drop" in spec["relief"][name]:
                low = table({**spec["relief"][name], "add": spec["relief"][name]["drop"]}, side[:, 0], side[:, 1])
                for i in own:
                    half.p[i][1] += low[i] * np.clip(sign * ahead[i] / 8, 0, 1)
    hole = set(slices[0])
    for line in spec.get("lines", []):
        line = np.array(line, float)
        reach = line[-1, 0]
        value = lambda v, line=line: np.interp(v[:, 0], line[:, 0], line[:, 1]) - v[:, 1]
        end = min(hole, key=lambda i: np.hypot(*(half.p[i][:2] - line[-1])))

        def held(v, value=value, end=half.p[end].copy()):
            g = value(v)
            g[np.abs(v - end).sum(1) < 1e-6] = 0
            return g
        half.cut(held, hole, lambda f: all(half.p[i][2] > middle_at(half, rings, half.p[i]) - 1e-6 and half.p[i][0] < reach + 12 for i in f))
    worn = garment() if spec.get("garment") else None
    values = []
    if worn:
        up = lambda line: np.concatenate([[(line[0, 0], line[0, 1] - 200)], line])
        neck, back, hole_line = up(worn["neck"]), up(worn["back"]), up(worn["hole"])
        neck, back = (np.concatenate([v, [(-200, v[-1, 1])]]) for v in (neck, back))
        a, b = hole_line[-6], hole_line[-1]
        down = (worn["low"] - b[1]) * 0.7
        hole_line = np.concatenate([hole_line, [b + (b - a) / max((b - a)[1], 1e-9) * down, (b[0] + 60, worn["low"])]])

        def collar(v):
            z = np.array([middle_at(half, rings, w) for w in v])
            t = np.clip((v[:, 2] - z) / 6 + 0.5, 0, 1)
            return -(t * beside(neck, v[:, :2]) + (1 - t) * beside(back, v[:, :2]))

        def sleeve(v):
            return beside(hole_line, v[:, :2])
        firm = hole | set(rings[-1]) | {i for r in slices for i in r}
        keep = set(int(i) for i in skin.neck)
        bend = 0.0018 * (DATA["points"]["sole"]["middle"][1] - DATA["points"]["crown"]["middle"][1])
        for edge in (collar, sleeve):
            at = half.cut(edge, firm | keep, beyond=hole if edge is sleeve else ())
            half.follow(edge, at, bend)
            values.append(edge)
    half.tidy()
    half.write()
    if not worn:
        return None
    regions = {}
    p = np.array(half.p)
    g = [v(p) for v in values]
    g[1][list(hole)] = np.maximum(g[1][list(hole)], 0)
    for i in half.torso():
        f = skin.faces[i]
        regions[i] = regions[half.pair[i]] = "skin" if any(np.mean(v[f]) > 0 for v in g) else "suit"
    return regions


def middle_at(half, rings, w):
    """Halfway between the back and the front of the torso at the height of a place."""
    v = sorted((half.p[r[len(r) // 4]][1], (half.p[r[0]][2] + half.p[r[len(r) // 2]][2]) / 2) for r in rings)
    return np.interp(w[1], *zip(*v))
