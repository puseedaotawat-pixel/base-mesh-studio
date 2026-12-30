"""Bunches: hair gathered at one place of the head and tied, that hangs down beside it or stands off (a pigtail).

The front view (or the back view) shows them beside the head: hair on the figure that leaves the head at one narrow
place, with the ground between the two further on. The way of the hair is followed from there to the end of the bunch,
and each is one closed body: rings across that way, with a ridge for every lock, and at the end every lock runs out
into a point of its own. How deep it lies, and what holds it, is read from the side view. The rest of the hair is made
as if they were not there.
"""
import copy
import heapq

import numpy as np

from hair_loft import key_rows, rings_body
from hair_paint import linear
from hair_pixels import away, drop, grown, labels, nearest_surface, slid
from hair_tint import filled
from hair_views import spans
from sheet import blur, closed, feature, opened, soft, unspilled

FAT = .6                # a bunch is narrower than twice this: what an opening so wide takes off the head
AREA = .35              # and at least so large, in units squared
FAR = .4                # it reaches so far out from the head
NECK = .55              # it is held by no more than this share of its length
FREE = .3               # and in this share of its rows the ground shows between it and the head
REACH = .15             # it runs on into the head where there is hair for so far
HAIR = .4               # so much of it has the hair's own colour
ODD = .5                # what holds it differs so much from the hair's colour
ENDS = 4                # locks it runs out into
LOCKS = 6               # ridges round a bunch
GROOVE = .16            # how deep it is cut between two of them, as a share


def before_ears(V, thick=.05, wide=.45, least=.25):
    """The loose locks before the ears, which are not tied with the rest: the side view shows a narrow strip of hair there
    with skin behind it. Each is a flat lock on the cheek that starts under the hair above it and runs out into a point.
    thick: how far they stand off; wide: they are narrower; least: and longer."""
    if "side" not in V.mask:
        return []
    u, W, rows, skin = V.u, V.W, {}, V.skulls["side"]
    m = closed(V.mask["side"], .02 * u)
    for y in range(int(V.iris - .6 * u), int(V.chin)):
        its = [(a - W, b - W) for a, b in zip(*spans(m[y])) if a - W > V.q["ear_z"] + .1 * u and b - a > .02 * u]
        # below the first row it goes on where it was, and gets no wider
        its = [r for r in its if r[1] - r[0] < wide * u and r[0] < V.q["ear_z"] + .8 * u
               and (not rows or min(r[1], last[1]) > max(r[0], last[0]))]
        if its:
            rows[y] = last = min(its, key=lambda r: r[0])
        elif rows and y - max(rows) > .08 * u:
            if max(rows) - min(rows) > least * u:
                break
            rows = {}
    if not rows or max(rows) - min(rows) < least * u:
        return []
    y = np.array(sorted(rows))
    a, b = (np.interp(np.arange(y[0], y[-1] + 1), y, [rows[i][j] for i in y]) for j in (0, 1))
    a, b = (blur(e[:, None], .05 * u, 0)[:, 0] for e in (a, b))
    rings, down = [], np.linspace(0, len(a) - 1, 6)
    for i, d in enumerate([-.18 * u, *down]):
        j, row = int(max(d, 0)), min(y[0] + max(d, 0), y[-1])
        middle, half = (a[j] + b[j]) / 2, max((b[j] - a[j]) / 2, .02 * u)
        z = middle + half * np.array([-1, 0, 1, 0]) * (.8 if d < 0 else 1)
        line = skin[int(np.clip(row + min(d, 0), 0, V.R - 1))]
        on = np.nonzero(np.isfinite(line))[0]
        if not len(on):
            return []
        x = np.interp(z + W - .5, on, line[on])
        out = u * np.array([.005, thick, .005, -.04]) * (1 - .5 * max(d, 0) / down[-1])
        ring = np.stack([x + out, np.full(4, row + min(d, 0) + .5), z], 1)
        rings.append(ring if d < down[-1] else ring[1:2] + (0, .03 * u, 0))
    mirrored = [r[::-1] * (-1, 1, 1) for r in rings]
    return [rings_body(rings), rings_body(mirrored)]


class Bunch:
    """One bunch: `side` (1, -1), `mask` its pixels in the front (or back) view `view`, `root` the place where it is
    held (column from the middle, row), `held` how far along the head it is held, `band` the colour of what holds it
    (or None), `z` how far ahead that lies."""
    def __init__(self, side, view, mask, root, held):
        self.side, self.view, self.mask, self.root, self.held, self.band, self.z = side, view, mask, root, held, None, None


def beside(V, k):
    """The bunches a view shows."""
    u, W, row = V.u, V.W, np.arange(V.R)[:, None]
    hair = V.on[k] & ~V.skinny[k] & (V.mask[k] | V.worn[k] | (row < V.chin + .1 * u))
    body = np.isfinite(V.depth[k]) & (row < V.chin + .5 * u)
    whole = closed(hair | body, .03 * u)
    pad = int(FAT * u) + 2
    core = opened(np.pad(whole, pad), FAT * u)[pad:-pad, pad:-pad]
    out, far = [], away(~core, 2 * u)
    lab = labels(opened(hair & ~core & (far > .06 * u), .03 * u))
    n = np.bincount(lab.ravel())
    n[0] = 0
    for i in np.nonzero(n > AREA * u * u)[0]:
        m = lab == i
        rows, side = np.nonzero(m.any(1))[0], 1 if (np.nonzero(m)[1] + .5 - W).mean() > 0 else -1
        if far[m].max() < FAR * u or (m & V.mask[k]).sum() < HAIR * n[i]:
            continue
        # Row by row inwards: the ground, or hair that runs on into the head
        free, held = 0, []
        for y in rows:
            x = np.nonzero(m[y])[0]
            line = hair[y, x[-1] + 1:] if side < 0 else hair[y, :x[0]][::-1]
            ground = V.on[k][y, x[-1] + 1:W] if side < 0 else V.on[k][y, W:x[0]]
            free += (~ground).sum() > .02 * u
            if len(line) and line[:max(int(REACH * u), 1)].all():
                held.append(y)
        if free < FREE * len(rows) or not held:
            continue
        held = max(np.split(np.array(held), np.nonzero(np.diff(held) > .05 * u)[0] + 1), key=len)
        if len(held) > NECK * len(rows):
            continue
        out.append(tied(V, k, side, m, hair, held))
    return out


def tied(V, k, side, m, hair, held):
    """The bunch m of a view with the place where it is tied: where it is narrowest between itself and the head. held:
    the rows in which it runs on into the head."""
    u, W = V.u, V.W
    y = int(np.median(held))
    x = np.nonzero(m[y])[0]
    x, lines = x[0] if side > 0 else x[-1], []
    for c in range(int(.45 * u)):
        q = x - side * c
        r = [(a, b) for a, b in zip(*spans(hair[:, q])) if a - .1 * u <= y < b + .1 * u]
        if not r:
            break
        a, b = max(r, key=lambda e: e[1] - e[0])
        y = (a + b) / 2
        lines.append((b - a, q, a, b))
    n, q, a, b = min(lines)
    # What lies between the bunch and the tie is the bunch's
    row, column = np.arange(V.R)[:, None], np.arange(2 * W)[None]
    near = hair & ((column - q) * side >= 0) & ((column - x) * side <= .05 * u) & (row >= a - .15 * u) & (row < b + .15 * u)
    return Bunch(side, k, m | near, (q + .5 - W, (a + b) / 2), n)


def found(V):
    """The bunches of a hair, the one of each side from the view that shows it best."""
    best = {}
    for k in ("front", "back"):
        if k in V.mask:
            for b in beside(V, k):
                if b.side not in best or b.mask.sum() > 1.3 * best[b.side].mask.sum():
                    best[b.side] = b
    return list(best.values())


# ------------------------------------------------------------------ how one lies

def ways(m, start, step):
    """How far every pixel of m is from the pixels `start` on a way that stays in m; inf where there is none. step: in
    how many pixels the ways are measured."""
    d, heap = np.full(m.shape, np.inf), [(0., int(y), int(x)) for y, x in np.argwhere(start & m)]
    for _, y, x in heap:
        d[y, x] = 0
    heapq.heapify(heap)
    around = [(a, b, float(np.hypot(a, b))) for a in range(-2, 3) for b in range(-2, 3) if abs(a) + abs(b) in (1, 2, 3)]
    h, w = m.shape
    while heap:
        e, y, x = heapq.heappop(heap)
        if e > d[y, x]:
            continue
        for a, b, n in around:
            i, j = y + a, x + b
            if 0 <= i < h and 0 <= j < w and m[i, j] and e + n < d[i, j] - 1e-9:
                d[i, j] = e + n
                heapq.heappush(heap, (e + n, i, j))
    return d


class Way:
    """The way of a bunch from its tie to its end, in the view: its two edges `a` and `b` (column from the middle, row)
    at every place, and `d`, how far along that is. a is the upper or outer edge at the tie."""
    def __init__(self, V, bunch):
        u, W = V.u, V.W
        m = closed(bunch.mask, .05 * u)
        x, y = np.arange(2 * W)[None] + .5 - W, np.arange(V.R)[:, None] + .5
        start = m & (np.abs(x - bunch.root[0]) < .05 * u) & (np.abs(y - bunch.root[1]) < bunch.held / 2 + 1)
        far, step = ways(m, start, u), .06 * u
        on = np.isfinite(far)
        n = (far[on] / step).astype(int)
        p = np.stack([(x + 0. * y)[on], (y + 0. * x)[on]], 1)
        count = np.bincount(n)
        last = np.nonzero(count > .08 * np.median(count))[0][-1]
        c = np.stack([np.bincount(n, p[:, i]) / np.maximum(count, 1) for i in (0, 1)], 1)[:last + 1]
        c = blur(c, 1.5, 0)
        t = np.gradient(c, axis=0)
        t = blur(t, 1.5, 0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        across = np.stack([t[:, 1], -t[:, 0]], 1)
        if across[0, 1] > 0:
            across = -across
        lo, hi = np.zeros(last + 1), np.zeros(last + 1)
        for i in range(last + 1):
            q = (p[n == i] - c[i]) @ across[i]
            lo[i], hi[i] = np.percentile(q, (3, 97)) if len(q) else (0, 0)
        lo, hi = (blur(v[:, None], 1.2, 0)[:, 0] for v in (lo, hi))
        self.d, self.a, self.b, self.t = (np.arange(last + 1) + .5) * step, c + across * hi[:, None], c + across * lo[:, None], t
        self.wide = hi - lo
        self.end = p[np.argmax(np.where(n <= last, far[on], -1))]
        self.mask, self.far = m, far

    def at(self, d):
        """Both edges at places along the way."""
        return [np.stack([np.interp(d, self.d, v[:, i]) for i in (0, 1)], -1) for v in (self.a, self.b)]


class Bunches:
    """All bunches of a hair: `full` the views as they are; `parts` the finished bodies (points, triangles) and `bands`
    what holds them, each with its body and colour. None of them: `parts` is empty."""
    def __init__(self, V):
        self.full, self.u, self.parts, self.bands = V, V.u, [], []
        self.all = found(V)
        if not self.all or "side" not in V.mask:
            self.all = []
            return
        self.back = self.silhouette()
        try:
            self.ties()
            for b in self.all:
                self.build(b)
        except (ValueError, IndexError):    # too odd a shape: the hair is made without them
            self.all, self.parts, self.bands = [], [], []

    def silhouette(self):
        """How far back the figure reaches in every row of the side view."""
        V, u = self.full, self.u
        m = opened(V.on["side"] & ~V.skinny["side"], .03 * u)
        v = np.array([np.nonzero(q)[0][0] + .5 - V.W if q.any() else np.nan for q in m])
        ok = np.nonzero(~np.isnan(v))[0]
        return np.interp(np.arange(V.R), ok, v[ok])

    def ties(self):
        """What holds the bunches: its colour where it is not the hair's, and the place where the side view shows it."""
        V, u, W, row = self.full, self.u, self.full.W, np.arange(self.full.R)[:, None]
        pic = {k: unspilled(V.pic[k], V.on[k]) for k in V.mask}
        f = {k: feature(pic[k]) for k in V.mask}
        usual = {k: np.median(f[k][V.plain[k]], 0) for k in V.mask}
        off = lambda k, c: np.sqrt(((f[k] - c) ** 2).sum(-1))
        hue = {k: np.sqrt(((f[k] - usual[k])[..., :2] ** 2).sum(-1)) for k in V.mask}
        best = None
        for b in self.all:
            for k in [k for k in ("front", "back") if k in V.mask]:
                x = np.arange(2 * W)[None] + .5 - W
                m = (np.abs(x - b.root[0]) < .16 * u) & (np.abs(row - b.root[1]) < .6 * b.held) & V.on[k]
                m &= (away(V.on[k], .1 * u) > max(.035 * u, 2.2)) & ~V.skinny[k]
                m = [opened(m & q, .012 * u) for q in (hue[k] > ODD, off(k, usual[k]) > ODD)]   # another colour, else another shade
                m = next((q for q in m if q.sum() > .012 * u * u), None)
                if m is None:
                    continue
                m &= off(k, usual[k]) >= np.percentile(off(k, usual[k])[m], 30)
                c = np.median(f[k][m], 0)
                if b.band is None:
                    light = pic[k][m].mean(-1)
                    b.band = np.median(pic[k][m][light >= np.median(light)], 0)
                like = (off("side", c) < .6 * off("side", usual["side"])) & (off("side", c) < ODD) & V.on["side"]
                like &= (np.abs(row - b.root[1]) < .35 * u) & (x < V.q["ear_z"] + .3 * u)
                like = drop(opened(like, .015 * u), .008 * u * u)
                if like.any() and (best is None or like.sum() > best[0]):
                    best = like.sum(), float(np.median(np.nonzero(like)[1]) + .5 - W)
        for b in self.all:
            y = int(np.clip(b.root[1], 0, V.R - 1))
            b.z = best[1] if best else float(max(V.q["ear_z"] - .35 * u, self.back[y] + .35 * u))

    def deep(self, b, way, d):
        """How far ahead the middle of a bunch lies at places along its way, and half its depth there."""
        u, (p, q) = self.u, way.at(d)
        row, half = (p + q)[:, 1] / 2, np.linalg.norm(p - q, axis=1) / 2
        back = np.interp(row, np.arange(len(self.back)) + .5, self.back)
        deep = np.clip((b.z + .12 * u - back) / 2, .85 * half, 1.3 * half)
        middle = np.maximum(back + deep, b.z - 1.3 * half)
        t = np.clip(d / (.7 * u), 0, 1)
        t = t * t * (3 - 2 * t)
        return b.z * (1 - t) + middle * t, half * (1 - t) + deep * t

    def build(self, b):
        """The body of a bunch, and what holds it."""
        u, way, n = self.u, Way(self.full, b), 2 * LOCKS
        long = way.d[-1]
        thick = np.median(way.wide[len(way.wide) // 4:3 * len(way.wide) // 4])
        full = np.nonzero(way.wide > .72 * thick)[0][-1]
        split = float(np.clip(way.d[full], .5 * long, .68 * long))
        some = way.d <= split
        k = key_rows(way.d[some], [way.a[some, 0], way.a[some, 1], way.b[some, 0], way.b[some, 1]], .02 * u, 10)
        d = np.append(way.d[some][k][:-1], split)
        p, q = way.at(d)
        z, deep = self.deep(b, way, d)
        turn = np.arange(n) * 2 * np.pi / n
        ridge = np.where(np.arange(n) % 2 == 0, 1., 1 - GROOVE)

        def ring(p, q, z, deep, f=1., cut=1.):
            c, h, r = (p + q) / 2, (p - q) / 2, f * (1 - (1 - ridge) * cut)
            xy = c + (np.cos(turn) * r)[:, None] * h
            return np.stack([xy[:, 0], xy[:, 1], z + np.sin(turn) * r * deep], 1)

        # From inside the hair of the head, tight in the tie, then as wide as the picture has it
        tight = min(b.held / 2, .16 * u)
        up, root, out = np.array([0, -1.]), np.array(b.root), np.array([b.side, 0.])
        rings = [ring(root - out * .22 * u + up * tight * .8, root - out * .22 * u - up * tight * .8, b.z, tight * .8, 1, 0),
                 ring(root + out * .05 * u + up * tight, root + out * .05 * u - up * tight, b.z, tight, 1, .5)]
        for i in range(len(d)):
            if d[i] > .16 * u:
                rings.append(ring(p[i], q[i], z[i], deep[i]))
        x, t = self.ended(rings, way, split)
        self.parts.append((x, t))
        self.strays(b, way)
        if b.band is not None:
            loops = [ring(root + out * o * u + up * tight * g, root + out * o * u - up * tight * g, b.z, tight * g, 1, 0)
                     for o, g in ((-.07, 1.02), (-.05, 1.22), (.05, 1.22), (.07, 1.02))]
            self.bands.append({"body": rings_body(loops), "colour": b.band})

    def points(self, way, split):
        """The points a bunch ends in: the places on its way that are farther along than all round them, the farthest
        first."""
        u, far = self.u, np.where(np.isfinite(way.far), way.far, -1)
        most = slid(far, max(int(.1 * u), 1), np.max)
        r, q = np.nonzero((far == most) & (far > split + .12 * u))
        out = []
        for i in np.argsort(-far[r, q]):
            p = np.array([q[i] + .5 - self.full.W, r[i] + .5])
            if all(np.linalg.norm(p - e) > .14 * u for e in out):
                out.append(p)
        return out[:4] or [way.end]

    def ended(self, rings, way, split):
        """A closed body of the rings that runs out into `ENDS` locks, each to one of the points the picture's bunch
        ends in; those behind are a little shorter."""
        u, n, last = self.u, 2 * LOCKS, rings[-1]
        x, t = rings_body(rings)
        first = (len(rings) - 1) * n
        t = t[~(t >= first).all(1)]             # open at its end
        c, wide, points = last.mean(0), n // ENDS, self.points(way, split)
        across = last[0] - last[n // 2]
        across = across[:2] / max(np.linalg.norm(across[:2]), 1e-9)
        points = sorted(points, key=lambda p: -(p - c[:2]) @ across)
        locks = [[(1 + j * wide + i) % n for i in range(wide + 1)] for j in range(ENDS)]
        lie = [(last[k].mean(0) - c)[:2] @ across for k in locks]
        order, foot, more, faces = np.argsort(np.argsort(-np.array(lie), kind="stable"), kind="stable"), first + n, [c], []
        for j, k in enumerate(locks):
            e, behind = last[k].mean(0), last[k].mean(0)[2] < c[2]
            to = points[int(round(order[j] * (len(points) - 1) / (ENDS - 1)))]
            tip = e[:2] + (to - e[:2]) * (.86 if behind else 1.)
            row = np.interp(tip[1], np.arange(len(self.back)) + .5, self.back)
            tip = np.array([*tip, max(e[2] * .5 + c[2] * .5, row + .04 * u)])
            loop, before = np.concatenate([last[k], [c]]), [first + i for i in k] + [foot]
            m = len(before)
            # On its way it first keeps the direction the bunch has there, then bends to its point
            go = np.array([*way.t[np.searchsorted(way.d, split) - 1], 0.]) * np.linalg.norm(tip - e)
            for f, size in ((.35, .86), (.7, .52)):
                middle = e * (1 - f) ** 2 + 2 * f * (1 - f) * (e + go * .5) + tip * f ** 2
                at = foot + len(more)
                more += list(middle + (loop - loop.mean(0)) * size)
                for g in range(m):
                    h = (g + 1) % m
                    faces += [(before[g], before[h], at + h), (before[g], at + h, at + g)]
                before = list(range(at, at + m))
            at = foot + len(more)
            more.append(tip)
            faces += [(before[g], before[(g + 1) % m], at) for g in range(m)]
        x, faces = np.concatenate([x, more]), np.array(faces)
        # The same way round as the rest: an edge that both share runs the other way in the other
        have = {(int(p), int(q)) for f in t for p, q in zip(f, np.roll(f, -1))}
        if any((int(p), int(q)) in have for f in faces for p, q in zip(f, np.roll(f, -1))):
            faces = faces[:, ::-1]
        return x, np.concatenate([t, faces])

    def strays(self, b, way):
        """The points that stand off a bunch: what its body leaves of the picture's, each a lock of its own that grows
        out of the body."""
        u, W, (x, t) = self.u, self.full.W, self.parts[-1]
        over = np.isfinite(nearest_surface(x[:, 0] + W, x[:, 1], x[:, 2], t, b.mask.shape))
        rest = b.mask & ~grown(over, .015 * u) & (np.abs(np.arange(2 * W)[None] + .5 - W) > abs(b.root[0]) + .1 * u)
        lab = labels(rest)
        n = np.bincount(lab.ravel())
        n[0] = 0
        for i in np.argsort(-n)[:4]:
            if n[i] < .012 * u * u:
                break
            r, q = np.nonzero(lab == i)
            p = np.stack([q + .5 - W, r + .5], 1)
            tip = p[np.argmax(way.far[r, q] * np.isfinite(way.far[r, q]) + 2 * away(~over, u)[r, q])]
            out = np.linalg.norm(p - tip, axis=1)
            foot = p[np.argmax(out)]
            if out.max() < .15 * u:
                continue
            along = (tip - foot) / out.max()
            s, a = (p - foot) @ (-along[1], along[0]), (p - foot) @ along / out.max()
            half = max(np.ptp(s[(a > .1) & (a < .5)]) / 2 if ((a > .1) & (a < .5)).any() else 0, .045 * u)
            row = np.clip([foot[1], tip[1]], 0, None)
            near = [np.abs(x[:, 1] - v) < .3 * u for v in row]
            deep = [float(x[m if m.any() else slice(None), 2].mean()) for m in near]
            i = np.argmin(np.linalg.norm((way.a + way.b) / 2 - foot, axis=1))
            before = max(i - max(int(.45 * u / (way.d[1] - way.d[0])), 1), 0)
            start = (way.a[before] + way.b[before]) / 2 + (foot - (way.a[i] + way.b[i]) / 2) * .25
            inner = foot * .6 + (way.a[i] + way.b[i]) * .2
            near = (a > .35) & (a < .65)
            bow = p[near].mean(0) if near.any() else (foot + tip) / 2
            line, turn, rings = np.array([start, inner, bow, tip]), np.arange(5) * 2 * np.pi / 5, []
            for j, g in enumerate((.5, 1., .72)):
                go = line[j + 1] - line[max(j - 1, 0)]
                e = np.array([-go[1], go[0]]) / max(np.linalg.norm(go), 1e-9) * half * g
                c, f = line[j], j / 3
                rings.append(np.stack([c[0] + e[0] * np.cos(turn), c[1] + e[1] * np.cos(turn),
                                       deep[0] * (1 - f) + deep[1] * f + np.sin(turn) * half * 1.3 * g], 1))
            rings.append(np.array([[*tip, deep[1]]]))
            self.parts.append(rings_body(rings))

    def without(self, F):
        """The views F of the same hair as they would be without the bunches: the side view keeps the hair of the head
        under them."""
        u, W = self.u, F.W
        V = copy.copy(F)
        for name in ("mask", "worn", "cover", "over", "plain", "line", "on", "unsure"):
            setattr(V, name, {k: m.copy() for k, m in getattr(F, name).items()})
        x = np.arange(2 * W)[None] + .5 - W
        for k in F.mask:
            if k == "side":
                over = np.zeros_like(F.mask[k])
                for p, t in self.parts:
                    over |= np.isfinite(nearest_surface(p[:, 2] + W, p[:, 1], p[:, 0], t, over.shape))
                skull = np.isfinite(F.skulls[k])
                edge = np.array([np.nonzero(q)[0][0] + .5 - W if q.any() else np.nan for q in skull])
                ok = np.nonzero(~np.isnan(edge))[0]
                first = int(min(b.root[1] - .5 * u for b in self.all))
                above = [i for i in ok if first - .5 * u < i < first]
                thick = float(np.median(edge[above] - self.back[above])) if above else .15 * u
                thick = float(np.clip(thick, .1 * u, .3 * u))
                edge = np.interp(np.arange(F.R), ok, edge[ok])
                gone = grown(over, .05 * u) & (~grown(skull, thick) | (x < (edge - thick)[:, None])) & (np.arange(F.R)[:, None] > first)
            else:
                gone = np.zeros_like(F.mask[k])
                for b in self.all:
                    if b.view == k:
                        gone |= grown(b.mask, .05 * u) & (x * b.side > abs(b.root[0]) - .02 * u)
                    else:       # the other view shows it at the same place, a little otherwise
                        gone |= grown(b.mask, .2 * u) & (x * b.side > abs(b.root[0]) - .02 * u) & ~np.isfinite(F.depth[k])
            for name in ("mask", "worn", "cover", "over", "plain", "line", "on"):
                getattr(V, name)[k] &= ~gone
            # What holds a bunch, and its shade, lie on hair
            for b in self.all:
                at = b.z if k == "side" else b.root[0]
                near = np.hypot(x - at, np.arange(F.R)[:, None] - b.root[1]) < .65 * u
                lies = near & V.on[k] & ~F.skinny[k] & (F.worn[k] | F.cover[k] | grown(F.mask[k], .06 * u))
                V.mask[k] |= lies
                for name in ("worn", "cover", "over"):
                    getattr(V, name)[k] &= ~lies
        return V


class Drawn:
    """The hair's colours (hair_tint.Tint) with every pixel of the bunches as the pictures have it, for a painting."""
    def __init__(self, T, B):
        V, u = B.full, B.u
        self.T, own, pic = copy.copy(T), {}, {k: unspilled(V.pic[k], V.on[k]) for k in V.mask}
        for k in V.mask:
            m = np.zeros_like(V.mask[k])
            if k == "side":
                for p, t in B.parts:
                    m |= np.isfinite(nearest_surface(p[:, 2] + V.W, p[:, 1], p[:, 0], t, m.shape))
            else:
                for b in B.all:         # the other view shows it at about the same place
                    m |= (grown(b.mask, (0 if b.view == k else .15) * u) & (V.x * b.side > abs(b.root[0]) + .08 * u))
            f = feature(soft(pic[k], 1.))
            other = np.sqrt(((f - np.median(f[V.plain[k]], 0))[..., :2] ** 2).sum(-1)) > .8 * ODD
            m &= ~opened(other, .025 * u)           # the ground's colour or the tie's, not single dark pixels
            own[k] = away(m & V.on[k] & ~V.skinny[k], .1 * u) > max(1.5, .035 * u)
        self.T.pic = {k: filled(linear(pic[k]), m, .6 * u) if m.any() else T.pic[k] for k, m in own.items()}
        self.T.sure = {k: soft(m.astype(float), 1) for k, m in own.items()}

    def look(self, p, n, exact=4.):
        return self.T.look(p, n, exact)


class Held:
    """The colour of what holds the bunches, for a painting (hair_tint.painting): the same all over, a little darker
    where it turns down. colour: linear."""
    def __init__(self, colour):
        self.colour = colour

    def look(self, p, n, exact=4.):
        return self.colour * (1 - .12 * n[:, 1:2])
