"""Few triangles on a chart (hair_chart) that follow the tones of the picture: along the edges of the layers of hair
and the borders of light and shadow, so that each one can show one tone.
"""
from copy import copy

import numpy as np

from hair_fit import outward, pairs
from hair_paint import screen
from hair_pixels import away, bilinear, borders, drop, even_spots, simple, slid, spots, trimmed
from hair_plane import border, fans, filling, inside, parted, turn
from hair_tint import LUMA
from sheet import feature, soft

# 28 places spread over a triangle
PLACES = (np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)], float) + 1 / 3) / 7
SHAPE = .004            # how much a triangle's form counts against how even its tone is


def calm(m):
    """A mask with an even outline and without specks and pinholes, away from the picture's border."""
    m = ~drop(~drop(soft(m.astype(float), 1.2) > .5, 60), 30)
    m[:2] = m[-2:] = m[:, :2] = m[:, -2:] = False
    return m


def even(c, n):
    """Colours (linear) without the dark lines between locks that are no wider than n pixels."""
    y = np.log(np.maximum(c @ LUMA, 1e-4))
    plain = slid(slid(soft(y, .8), n, np.max), n, np.min)
    return c * np.exp(np.maximum(soft(plain, .7), y) - y)[..., None]


def tones(c, ok):
    """Colours (linear) as numbers whose distance tells how much they differ here: lightness more than hue."""
    f = feature(screen(c)) * (.35, .35, 1.8)
    f[~ok] = 0
    return f


class Cap:
    """A piece of flat hair: points `q` on a chart, triangles `t` counter-clockwise from outside, the places `x`
    and directions `n` of the points in space, `edge` the points of the rim. most: about how many triangles;
    thick: in units."""
    def __init__(self, C, T, most=80, thick=.11):
        self.C, self.u, self.thick = C, C.u, thick * C.u
        c, m = C.picture(T)[0], calm(C.region())
        wide, tall = (np.gradient(C.p / C.u, axis=a) for a in (1, 0))
        size = (np.linalg.norm(v, axis=2) for v in (wide, tall, np.cross(wide, tall)))
        lab = even_spots(spots(m, tones(c, C.ok), *size, .0004, .02, most), 1.6)
        # A line too many is no harm, a hole in the outline is
        for f in range(6):
            if self.polygons(lab, .07 * .85 ** f, .045 * .7 ** f, .1 * .75 ** f):
                break
        self.space()

    def at(self, q, a=None):
        """The place (or what else the picture a says) of points of the chart."""
        return self.C.at(q, a)

    def polygons(self, lab, tol, rim, short):
        """The borders between the spots as few straight lines, within tol (at the rim: rim), points nearer than
        `short` made one; then triangles between them. Whether the whole rim came out."""
        u, names, lines = self.u, {}, {}
        for line, sides in borders(lab):
            out = min(sides) < 0
            k = simple(self.at(line - .5) / u, rim if out else tol)
            if len(k) < 4 and (line[0] == line[-1]).all():
                k = sorted({0, len(line) // 3, 2 * len(line) // 3, len(line) - 1})
            ids = [names.setdefault(tuple(line[i].tolist()), len(names)) for i in k]
            for e in zip(ids, ids[1:]):
                e = min(e), max(e)
                lines[e] = lines.get(e, 0) + out
        q = np.array(list(names), float) - .5
        x, to, on = self.at(q) / u, list(range(len(q))), np.zeros(len(q), bool)
        on[[i for e, out in lines.items() if out for i in e]] = True

        def find(i):
            while to[i] != i:
                i = to[i]
            return i

        for (i, j), out in sorted(lines.items(), key=lambda e: np.linalg.norm(x[e[0][0]] - x[e[0][1]])):
            a, b = find(i), find(j)
            if a == b or np.linalg.norm(x[a] - x[b]) > (.6 * short if out else short) or on[a] and on[b] and not out:
                continue
            if on[b] and not on[a]:
                a, b = b, a
            if not on[a] and not on[b]:
                q[a] = (q[a] + q[b]) / 2
                x[a] = self.at(q[a:a + 1])[0] / u
            to[b] = a
        new = {}
        for (i, j), out in lines.items():
            a, b = find(i), find(j)
            if a != b:
                new[min(a, b), max(a, b)] = new.get((min(a, b), max(a, b)), 0) + out
        # Lines that two pieces of the outline share lie inside it
        rims, more = [e for e, out in new.items() if out % 2], [e for e, out in new.items() if out % 2 == 0]
        used, num = np.unique(np.array(rims + more), return_inverse=True)
        num = num.reshape(-1, 2)
        t, whole = filling(q[used], num[:len(rims)], [tuple(e) for e in num[len(rims):]])
        self.set(q[used], t)
        return whole

    def set(self, q, t):
        """Points and triangles, each corner that joins two fans parted. Returns the old number of every point."""
        t, old = parted(t, len(q))
        q, middle = q[old], q[t].mean(1) if len(old) == len(q) else q[old][t].mean(1)
        # Copies of one point move a little into their own triangles, so that the borders do not touch
        for v in np.nonzero(np.bincount(old)[old] > 1)[0]:
            d = middle[(t == v).any(1)].mean(0) - q[v]
            q[v] += d * min(.6 / max(np.hypot(*d), 1e-9), .3)
        self.q, self.t = q, t
        return old

    def space(self):
        """The points round the head, triangles counter-clockwise from outside."""
        self.x, self.n = self.at(self.q), self.at(self.q, self.C.n)
        self.n /= np.maximum(np.linalg.norm(self.n, axis=1, keepdims=True), 1e-9)
        n, a = outward(self.x, self.t)
        if ((n * self.n[self.t].mean(1)).sum(1) * a).sum() < 0:
            self.t = self.t[:, ::-1]
        self.edge = np.unique(border(self.t))

    def closed(self, x=None, room=None):
        """Outer side, rim and inner side in one: points and triangles. room: how far it is from the points down to
        the head; the rim fills that where it is more than its own thickness."""
        x, t, ids, n = self.x if x is None else x, self.t, self.edge, len(self.x)
        # As thick as it is told where the rim runs straight on, thin at a tip
        v, wide = x[t], np.zeros(n)
        for i in range(3):
            a, b = v[:, (i + 1) % 3] - v[:, i], v[:, (i + 2) % 3] - v[:, i]
            c = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
            np.add.at(wide, t[:, i], np.arccos(np.clip(c, -1, 1)))
        deep = self.thick * np.clip((wide - .45) / 1.5, .1, 1)
        if room is not None:
            deep = np.maximum(deep, room * np.clip((wide - .45) / 1.5, .25, 1))
        inner = x[ids] - self.n[ids] * deep[ids, None]
        place, e = np.full(n, -1), border(t)
        place[ids] = np.arange(len(ids))
        (a, b), num = e.T, place + n
        side = np.concatenate([np.stack([b, a, num[a]], 1), np.stack([b, num[a], num[b]], 1)])
        # The inner side has the points of the rim only
        f, _ = filling(self.q[ids], place[e])
        if {tuple(k) for k in border(f).tolist()} == {tuple(k) for k in place[e].tolist()}:
            f = f[:, ::-1]
        return np.concatenate([x, inner]), np.concatenate([t, side, f + n])


class Shade:
    """The hair's colours `c` on a chart, where there is any (`mask`), its light (`y`, a logarithm), also without the
    thin dark lines between locks (`plain`), the `areas` of one tone, the lines `borders` between them, and the
    `ledges`: where a lock ends over the next one, bright on its own side and dark on the other, where its shadow
    falls. A line is a list of places on the chart; those that meet end in the same place."""
    wide = .1               # a dark line's width at most, in units

    def __init__(self, C, T, folds=True):
        """folds: whether the hair is folded at the ledges. (Where the pictures are painted on, they show them.)"""
        self.C, self.T, self.u, r = C, (T := T.bare()), C.u, C.u / C.step
        self.mask = m = trimmed(calm(C.region()), .05 * r, .1 * r)
        m[:2] = m[-2:] = m[:, :2] = m[:, -2:] = False
        self.c, self.sure = C.picture(T, 14.)
        y = np.log(np.maximum(self.c @ LUMA, 1e-4))
        y = soft(np.where(C.ok & (C.hair > -.1 * self.u), y, np.median(y[m])), .8)
        n = max(1, round(self.wide / C.step))
        self.y, self.plain = y, slid(slid(y, n, np.max), n, np.min)
        self.light = {k: soft(np.log(np.maximum(c @ LUMA, 1e-4)), .8) for k, c in T.pic.items()}
        self.areas = self.parts()
        self.borders = [line - .5 for line, sides in borders(self.areas) if min(sides) >= 0]
        self.ledges = self.find() if folds else []

    def parts(self, start=.012, least=.01, most=260):
        """The number of the area of one tone that every place belongs to."""
        p, m = self.C.p / self.u, self.mask
        wide, tall = (np.gradient(p, axis=a) for a in (1, 0))
        size = (np.linalg.norm(v, axis=2) for v in (wide, tall, np.cross(wide, tall)))
        f = tones(self.c, self.C.ok)
        return even_spots(spots(m, f, *size, start * max(f[m].var(0).sum(), .01), least, most), .8)

    def beside(self, line):
        """For every place of a line: how much darker it is on its left than on its right, how much brighter it gets
        there further on, how much the way to the left points away from the crown, and how sure all that is. Each
        place is asked in the picture that shows it best, both sides in the same one."""
        C, V, u, q = self.C, self.C.V, self.u, line.astype(float)
        if len(q) > 10:
            q = np.stack([soft(np.pad(q[:, i:i + 1], ((9, 9), (0, 0)), "reflect", reflect_type="odd"), 2.)[9:-9, 0]
                          for i in (0, 1)], 1)
        unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        d, out = np.gradient(q, axis=0), unit(q - np.array(self.mask.shape) / 2)
        n = unit(np.stack([d[:, 1], -d[:, 0]], 1))
        x, way = C.at(q) / u, unit(C.at(q + 2 * n) - C.at(q - 2 * n))
        best = np.stack([bilinear(C.view[k][0], *q.T) for k in V.mask]).argmax(0)

        def tone(*far):
            v = np.zeros(len(q))
            for i, k in enumerate(V.mask):
                p = [(x + way * e) * u for e in far]
                a = 2 if k == "side" else 0
                v[best == i] = np.mean([bilinear(self.light[k], w[:, 1] - .5, w[:, a] + V.W - .5) for w in p], 0)[best == i]
            return v

        under = tone(.03, .055, .08)
        return tone(-.03, -.055, -.08) - under, tone(.2, .25, .3) - under, (n * out).sum(1), bilinear(self.sure, *q.T)

    def find(self, least=.14, shade=.07, most=.26, link=.32, long=.45):
        """The ledges among the borders, each with its dark side on the left. least: how much darker it is there;
        shade: how much brighter it gets further on, in the light that the lock over it lets through. A line without
        that is the piece between two ledges if it is darker by `most` beyond it; one longer than `link` only if it
        is darker by twice that and lies across the hair. long: how far ledges that hang together reach at least;
        both in units."""
        good, rest = [], []
        w = max(3, int(.12 * self.u / self.C.step) | 1)
        even = lambda v: np.convolve(np.pad(v, w // 2, "edge"), np.ones(w) / w, "valid")
        for line in self.borders:
            if len(line) < 4:
                rest.append(line)
                continue
            l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.C.at(line) / self.u, axis=0), axis=1))])
            best = [0, 0, []]
            for way in (line, line[::-1]):
                step, more, down, sure = self.beside(way)
                if down.mean() < -.35:              # the dark side would be the upper one
                    continue
                dark, at = (even(step) > least) & (sure > .5), l if way is line else l[-1] - l[::-1]
                sort = np.where(dark & (even(more) > shade), 2, np.where(dark & (even(step) > most), 1, 0))
                cut = [(k, way[a:b + 1], at[b] - at[a], np.abs(down[a:b + 1]).mean(), np.median(step[a:b + 1]))
                       for a, b, k in stretches(sort, at, .12)]
                best = max(best, [sum(c[2] for c in cut if c[0] > 1), sum(c[2] for c in cut if c[0]), cut],
                           key=lambda v: v[:2])
            for k, piece, size, down, step in best[2]:
                if k > 1:
                    good.append((piece, size < .35 and down < .5))
                elif k and (size < link or down > .75 and step > 2 * most):
                    rest.append(piece)
        # What leads from one ledge to another is one, too; short ones straight down the head that end nowhere are not
        ends = lambda line: [tuple(line[i].tolist()) for i in (0, -1)]
        while True:
            count = {}
            for line in [line for line, _ in good] + rest:
                for e in ends(line):
                    count[e] = count.get(e, 0) + 1
            loose = lambda line: min(count[e] for e in ends(line)) < 2
            stay = [line for line in rest if not loose(line)], [(line, weak) for line, weak in good if not (weak and loose(line))]
            if (len(stay[0]), len(stay[1])) == (len(rest), len(good)):
                break
            rest, good = stay
        return self.linked([line for line, _ in good] + rest, len(good), long)

    def linked(self, lines, n, long):
        """Lines (the first n are ledges) made one where one goes on in another, without the groups in which the
        ledges reach no further than `long`."""
        size = lambda line: np.linalg.norm(np.diff(self.C.at(line) / self.u, axis=0), axis=1).sum()
        ends, starts = {}, {}
        for i, line in enumerate(lines):
            starts.setdefault(tuple(line[0].tolist()), []).append(i)
            ends.setdefault(tuple(line[-1].tolist()), []).append(i)
        root = list(range(len(lines)))

        def top(i):
            while root[i] != i:
                i = root[i]
            return i

        for p in {*starts, *ends}:
            here = starts.get(p, []) + ends.get(p, [])
            for i in here[1:]:
                root[top(i)] = top(here[0])
        reach = np.zeros(len(lines))
        for i in range(n):
            reach[top(i)] += size(lines[i])
        after = {}
        for p, a in ends.items():
            b = starts.get(p, [])
            if len(a) == len(b) == 1 and a != b:
                after[a[0]] = b[0]
        out, before = [], set(after.values())
        for i in [i for i in range(len(lines)) if i not in before] + list(range(len(lines))):
            if reach[top(i)] <= long or lines[i] is None:
                continue
            way = [i]
            while way[-1] in after and after[way[-1]] != i:
                way.append(after[way[-1]])
            out.append(np.concatenate([lines[j][k > 0:] for k, j in enumerate(way)]))
            for j in way:
                lines[j] = None
        return out


def stretches(sort, l, short):
    """A line cut where its places are of another sort: first and last place and the sort of each piece, neighbours
    sharing a place. A piece shorter than `short` goes with the one beside it. l: how far along the line each
    place lies."""
    cut = [0, *(np.nonzero(np.diff(sort))[0] + 1).tolist(), len(sort) - 1]
    out = [[a, b, int(sort[a])] for a, b in zip(cut, cut[1:]) if b > a]
    while len(out) > 1:
        size = [l[b] - l[a] for a, b, _ in out]
        i = int(np.argmin(size))
        if size[i] >= short:
            break
        j = min((j for j in (i - 1, i + 1) if 0 <= j < len(out)), key=lambda j: -size[j])
        a, b = min(i, j), max(i, j)
        out[a:b + 1] = [[out[a][0], out[b][1], out[j][2]]]
        k = max(a - 1, 0)
        while k + 1 < len(out):                 # two of one sort side by side are one
            if out[k][2] == out[k + 1][2]:
                out[k:k + 2] = [[out[k][0], out[k + 1][1], out[k][2]]]
            else:
                k += 1
    return out


class Net(Cap):
    """The hair of the head: triangles as even in tone as they can be, which begin at the borders between the areas of
    one tone, with the ledges as edges. S: its Shade; first: how near the points lie to each other at the start; rim:
    how closely the outline is followed; both in units. `c`: the hair's colours without the dark lines."""
    def __init__(self, S, first, rim, thick=.11):
        self.C, self.u, self.mask = S.C, S.C.u, S.mask
        C, u, V = self.C, self.u, S.C.V
        y = np.log(np.maximum(S.c @ LUMA, 1e-4))
        self.thick, self.c = thick * u, S.c * np.exp(np.maximum(soft(S.plain, .7), y) - y)[..., None]
        # What a flat triangle covers in the view that sees it best; last the chart itself, for what none sees well
        self.views = list(V.mask)
        self.face = np.stack([C.view[k][0] for k in self.views] + [np.full(self.mask.shape, .25)])
        seen = [even(S.T.pic[k], max(1, round(S.wide * u))) for k in self.views] + [self.c]
        self.pics = np.zeros((len(seen), *np.max([a.shape[:2] for a in seen], 0), 3), np.float32)
        self.light = np.zeros(self.pics.shape[:3], np.float32)          # a logarithm
        for a, light, b in zip(self.pics, self.light, seen):
            a[:b.shape[0], :b.shape[1]] = tones(b, np.ones(b.shape[:2], bool))
            light[:b.shape[0], :b.shape[1]] = np.log(np.maximum(b @ LUMA, 1e-4))
        pts, self.rims = self.rim(rim)
        q, self.held, lines = self.lined(S, pts)
        self.fix = np.arange(len(q)) < len(pts)
        self.fix[[v for e in self.held for v in e]] = True
        more = self.spread(q, 1.4 * first)
        self.q = np.concatenate([q, more[self.within(more, pts)]])
        self.fix, self.rng = np.pad(self.fix, (0, len(self.q) - len(q))), np.random.default_rng(1)
        self.t = filling(self.q, self.rims, [*self.held, *lines])[0]
        there = {(min(e), max(e)) for e in np.concatenate([self.t[:, k] for k in ([0, 1], [1, 2], [2, 0])]).tolist()}
        self.held = {e: d for e, d in self.held.items() if e in there}
        self.area = self.usual = self.areas(self.q[self.t]).sum()

    def within(self, p, pts, by=1.5):
        """Which places lie inside the outline (its points: pts), at least `by` pixels from it."""
        a, b = pts[self.rims[:, 0]], pts[self.rims[:, 1]]
        s = np.clip(((p[:, None] - a) * (b - a)).sum(2) / np.maximum(((b - a) ** 2).sum(1), 1e-9), 0, 1)
        far = np.linalg.norm(p[:, None] - a - (b - a) * s[..., None], axis=2).min(1)
        return inside(p, pts, self.rims) & (far > by)

    def lined(self, S, pts, near=.12, tol=.05):
        """The points `pts` and the corners of the ledges and of the other borders between tones, none nearer than
        `near` units to an earlier one; the ledges' edges, each with the way to its dark side, and the others'. tol:
        how closely a ledge is followed, in units."""
        u, q, a, b = self.u, [tuple(p) for p in pts.tolist()], pts[self.rims[:, 0]], pts[self.rims[:, 1]]
        x, name, held, lines, both = [p for p in self.at(pts) / u], {}, {}, [], []

        def point(p, new=True):
            if p not in name:
                v = self.at(np.array([p]))[0] / u
                d = np.linalg.norm(np.array(x) - v, axis=1)
                if d.min() >= near and not (new and self.within(np.array([p]), pts)[0]):
                    return None
                name[p] = int(d.argmin()) if d.min() < near else len(q)
                if d.min() >= near:
                    q.append(p)
                    x.append(v)
            return name[p]

        def over(p, r):
            """Whether the way from p to r leads over the outline."""
            s = [turn(np.array(p), np.array(r), v.T) for v in (a, b)], [turn(a.T, b.T, np.array(v)) for v in (p, r)]
            return bool(((s[0][0] * s[0][1] < -1e-6) & (s[1][0] * s[1][1] < -1e-6)).any())

        for line in sorted(S.ledges, key=len, reverse=True):
            k = [point(tuple(p.tolist())) for piece in self.apart(line) for p in self.straight(piece, tol)]
            for i, j in zip(k, k[1:]):
                if i is not None and j is not None and i != j and max(i, j) >= len(pts) and not over(q[i], q[j]):
                    d, e = np.array(q[j]) - q[i], (min(i, j), max(i, j))
                    d = np.array([d[1], -d[0]])
                    if e in held and held[e] @ d < 0:
                        both.append(e)
                    held[e] = d
        # A line that goes out and comes back parts nothing, and neither does a short one that ends nowhere
        for e in both:
            held.pop(e, None)
        while True:
            count = np.bincount(np.array(list(held), int).ravel(), minlength=len(q))
            loose = [(i, j) for i, j in held if np.linalg.norm(x[i] - x[j]) < 2 * near
                     and (i >= len(pts) and count[i] < 2 or j >= len(pts) and count[j] < 2)]
            if not loose:
                break
            for e in loose:
                del held[e]
        ends = np.array([(x[a], x[b]) for a, b in held]).reshape(-1, 2, 3)

        def beside(p):
            """Whether a place lies next to a ledge."""
            if not len(ends):
                return False
            v, e = self.at(np.array([p]))[0] / u - ends[:, 0], ends[:, 1] - ends[:, 0]
            s = np.clip((v * e).sum(1) / np.maximum((e * e).sum(1), 1e-9), 0, 1)
            return np.linalg.norm(v - e * s[:, None], axis=1).min() < .6 * near

        for line in S.borders:
            p = [tuple(line[i].tolist()) for i in simple(self.flat(line), .04)]
            k = [point(v, not beside(v)) for v in p]
            lines += [(i, j) for i, j in zip(k, k[1:]) if i is not None and j is not None and i != j
                      and (min(i, j), max(i, j)) not in held and not over(q[i], q[j])]
        return np.array(q), held, lines

    def apart(self, line):
        """A line cut where another view sees it best."""
        i, j = np.clip(line.round().astype(int), 0, np.array(self.mask.shape) - 1).T
        l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.at(line) / self.u, axis=0), axis=1))])
        return [line[a:b + 1] for a, b, _ in stretches(self.face[:-1, i, j].argmax(0), l, .2)]

    def straight(self, line, tol):
        """The corners of a line drawn as few straight ones: where those meet that fit its pieces best."""
        f, line = self.flat(line), line.astype(float)
        k = simple(f, tol)
        out, fits = line[k].copy(), []
        for a, b in zip(k, k[1:]):
            p = f[a:b + 1]
            r = np.minimum(np.linalg.norm(p - p[0], axis=1), np.linalg.norm(p - p[-1], axis=1))
            p = p[r > .05] if (r > .05).sum() > 4 else p
            fits.append((p.mean(0), np.linalg.svd(p - p.mean(0), full_matrices=False)[2][0]))
        for i in range(1, len(k) - 1):
            (p, d), (r, e) = fits[i - 1], fits[i]
            cross = d[0] * e[1] - d[1] * e[0]
            if abs(cross) < .2:
                continue
            to = p + d * (((r - p)[0] * e[1] - (r - p)[1] * e[0]) / cross) - f[k[i]]
            if np.linalg.norm(to) > 2 * tol:
                continue
            c = line[k[i]]                          # the step on the chart that makes this one in the view
            J = np.stack([(self.flat(c[None] + v)[0] - self.flat(c[None] - v)[0]) / 2 for v in np.eye(2)], 1)
            if abs(np.linalg.det(J)) > 1e-5:
                step = np.linalg.solve(J, to)
                out[i] = c + step * min(1, 5 / max(np.linalg.norm(step), 1e-9))
        return out

    def fewer(self, want):
        """The net with about `want` triangles, ready for use. This one can go on to even fewer."""
        self.usual = self.area / want
        for _ in range(3):
            self.flip()
            self.move(3.)
        while len(self.t) > want and self.leave_out(.08, want):
            for s in (3., 1.5):
                self.flip()
                self.move(s)
        net = copy(self)
        for s in (4, 3, 2, 3, 2, 1, 2, 1, 1, .7, .7):
            net.flip()
            net.move(s)
        for _ in range(3):
            net.flip()
        old = net.set(net.q, net.t)
        used, num = np.unique(net.t, return_inverse=True)
        back = np.full(len(old), -1)
        back[used] = np.arange(len(used))
        net.q, net.t = net.q[used], num.reshape(-1, 3)
        net.held = {(min(back[a], back[b]), max(back[a], back[b])): d for (a, b), d in self.held.items()
                    if back[a] >= 0 and back[b] >= 0}
        net.space()
        return net

    def rim(self, tol):
        """The region's outline as few straight lines: points, and lines as pairs of their numbers."""
        pts, lines = [], []
        for line, _ in borders(np.where(self.mask, 0, -1)):
            line = line[:-1] if (line[0] == line[-1]).all() else line
            line = np.roll(line, -int(np.linalg.norm(line - np.array(self.mask.shape) / 2, axis=1).argmax()), 0)
            x = self.at(line - .5) / self.u
            k = simple(np.concatenate([x, x[:1]]), tol)[:-1]
            k = culled(x, pointed(x, k if len(k) > 2 else [0, len(line) // 3, 2 * len(line) // 3]))
            lines += [(len(pts) + i, len(pts) + (i + 1) % len(k)) for i in range(len(k))]
            pts += [line[i] - .5 for i in k]
        return np.array(pts, float), np.array(lines)

    def spread(self, pts, first):
        """Points all over the region, none nearer than `first` to another one."""
        c = np.argwhere(self.mask & (away(self.mask, 6) > 3)).astype(float)
        c = c[np.random.default_rng(0).permutation(len(c))]
        p, ok, keep = self.at(c) / self.u, np.ones(len(c), bool), []
        for x in self.at(pts) / self.u:
            ok &= ((p - x) ** 2).sum(1) > (.7 * first) ** 2
        for i in range(len(c)):
            if ok[i]:
                keep.append(i)
                ok &= ((p - p[i]) ** 2).sum(1) > first ** 2
        return c[keep]

    def flat(self, line):
        """A line of the chart as the view has it that sees most of it best, in units."""
        i, j = np.clip(line.round().astype(int), 0, np.array(self.mask.shape) - 1).T
        k, x = self.face[:-1, i, j].sum(1).argmax(), self.at(line) / self.u
        return x[:, [1, 2 if self.views[k] == "side" else 0]]

    def corners(self, v):
        """The corners of triangles of the chart in space, in units."""
        return self.at(v.reshape(-1, 2)).reshape(-1, 3, 3) / self.u

    def areas(self, v):
        p = self.corners(v)
        return np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2

    def pixels(self, v, p, places):
        """For triangles of the chart (corners v, in space p): the pixels that they cover as flat pieces, at these
        places of each, as numbers of `pics` and its rows and columns."""
        at, V, u = np.clip(v.mean(1).round().astype(int), 0, np.array(self.mask.shape) - 1), self.C.V, self.u
        k = self.face[:, at[:, 0], at[:, 1]].argmax(0)
        x, q = np.einsum("bc,fcd->fbd", places, p * u), np.einsum("bc,fcd->fbd", places, v)
        own, side = (k == len(self.views))[:, None], (k == self.views.index("side"))[:, None]
        i = np.where(own, q[..., 0], x[..., 1] - .5)
        j = np.where(own, q[..., 1], np.where(side, x[..., 2], x[..., 0]) + V.W - .5)
        return (k[:, None], np.clip((i + .5).astype(int), 0, self.pics.shape[1] - 1),
                np.clip((j + .5).astype(int), 0, self.pics.shape[2] - 1))

    def cost(self, v):
        """For triangles of the chart (corners): how uneven the picture's tone is inside, and how thin they are."""
        p = self.corners(v)
        e = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 0] - p[:, 2]], 1)
        a = np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1) / 2
        good = 4 * 3 ** .5 * a / np.maximum((e ** 2).sum(2).sum(1), 1e-12)
        form = (np.maximum(1 - good, 0) ** 2 * 1.6 + np.maximum(.35 - good, 0) ** 2 * 30 + .15 * (a / self.usual) ** 2)
        b, c = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
        flat = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        f = self.pics[self.pixels(v, p, PLACES)]
        return a * f.var(1).sum(1) + SHAPE * self.usual / .05 * form + np.where(flat > .5, 0, 1e3)

    def move(self, step):
        """Points that are not held go a step to where their triangles fit better, no two neighbours at once."""
        q, t, v = self.q, self.t, self.t.ravel()
        ok = ~self.fix[v]
        f, c, v = (np.arange(len(v)) // 3)[ok], (np.arange(len(v)) % 3)[ok], v[ok]
        now = np.bincount(v, self.cost(q[t])[f], len(q))
        best, to = now.copy(), q.copy()
        for a in np.arange(8) * np.pi / 4 + self.rng.random() * .8:
            d, w = step * np.array([np.sin(a), np.cos(a)]), q[t[f]]
            w[np.arange(len(f)), c] += d
            e = np.bincount(v, self.cost(w), len(q))
            g = e < best - 1e-9
            best[g], to[g] = e[g], q[g] + d
        gain, top = now - best, np.zeros(len(q))
        e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
        np.maximum.at(top, e[:, 0], gain[e[:, 1]])
        np.maximum.at(top, e[:, 1], gain[e[:, 0]])
        self.q = np.where(((gain > 1e-9) & (gain > top))[:, None], to, q)

    def leave_out(self, share, want):
        """The points that are missed least go, each onto one of its neighbours: this share of them at most, and
        not below `want` triangles. How many went."""
        q, t, n = self.q, self.t, len(self.q)
        now, fan, ways, F, C = self.cost(q[t]), fans(t, n), [], [], []
        for v in range(n):
            if self.fix[v] or not fan[v]:
                continue
            for w in {w for i in fan[v] for w in t[i].tolist()} - {v}:
                rest = [i for i in fan[v] if w not in t[i]]
                if len(rest) == len(fan[v]) - 2:
                    F += [(i, len(ways), w) for i in rest]
                    C += [t[i].tolist().index(v) for i in rest]
                    ways.append((v, w))
        if not ways:
            return 0
        (f, way, to), ways = np.array(F).T, np.array(ways)
        tri = t[f].copy()
        tri[np.arange(len(f)), C] = to
        before = np.array([sum(now[i] for i in fan[v]) for v in range(n)])
        more = np.bincount(way, self.cost(q[tri]), len(ways)) - before[ways[:, 0]]
        locked, alive, t, gone = np.zeros(n, bool), np.ones(len(t), bool), t.copy(), 0
        for i in np.argsort(more):
            if gone >= max(1, int(share * n)) or alive.sum() - 2 < want or more[i] > 100:
                break
            v, w = ways[i]
            ring = np.unique(t[fan[v]])
            # The two may share no more than two neighbours
            if locked[ring].any() or len((set(ring.tolist()) & set(np.unique(t[fan[w]]).tolist())) - {v, w}) > 2:
                continue
            locked[ring], gone = True, gone + 1
            for f in fan[v]:
                if w in t[f]:
                    alive[f] = False
                else:
                    t[f][t[f] == v] = w
        self.t = t[alive]
        return gone

    def flip(self):
        """The other diagonal where it serves better; the lines between locks stay."""
        t, n = self.t, len(self.q)
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).astype(np.int64)
        f, far = np.tile(np.arange(len(t)), 3), np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        k = e.min(1) * n + e.max(1)
        o = np.argsort(k, kind="stable")
        same = np.nonzero(k[o][1:] == k[o][:-1])[0]
        i, j = o[same], o[same + 1]
        ok = ~np.isin(k[i], np.array([a * n + b for a, b in self.held], np.int64))
        i, j = i[ok], j[ok]
        (a, b), c, d, f, g = e[i].T, far[i], far[j], f[i], f[j]
        now, t1, t2 = self.cost(self.q[t]), np.stack([a, d, c], 1), np.stack([d, b, c], 1)
        gain = now[f] + now[g] - self.cost(self.q[t1]) - self.cost(self.q[t2])
        gain = np.where(np.isin(np.minimum(c, d) * n + np.maximum(c, d), k), -1, gain)
        top = np.zeros(len(t))
        np.maximum.at(top, f, gain)
        np.maximum.at(top, g, gain)
        go = (gain > 1e-9) & (gain >= top[f]) & (gain >= top[g])
        used = np.bincount(np.concatenate([f[go], g[go]]), minlength=len(t))
        go &= (used[f] == 1) & (used[g] == 1)
        self.t = t.copy()
        self.t[f[go]], self.t[g[go]] = t1[go], t2[go]

    def folds(self):
        """The lines between locks as edges of the net: two points, the bright triangle, the dark one."""
        out, middle = [], self.q[self.t].mean(1)
        for a, b, f, g in zip(*(v.tolist() for v in pairs(self.t))):
            if (a, b) in self.held:
                out.append((a, b, f, g) if (middle[g] - middle[f]) @ self.held[a, b] > 0 else (a, b, g, f))
        return out


def culled(x, k, least=.006):
    """The corners k of a closed line x without those that make hardly any difference, the least one first
    (Visvalingam): no crowd of tiny edges."""
    k = list(k)
    while len(k) > 5:
        p = x[k]
        area = np.linalg.norm(np.cross(np.roll(p, 1, 0) - p, np.roll(p, -1, 0) - p), axis=1) / 2
        i = int(area.argmin())
        if area[i] > least:
            break
        k.pop(i)
    return k


def pointed(x, k, short=.1):
    """Two corners close together at the end of a lock become one, the one that reaches further."""
    k, i = list(k), 0
    while i < len(k) and len(k) > 4:
        p = [x[k[(i + j) % len(k)]] for j in (-1, 0, 1, 2)]
        e = [p[1] - p[0], p[2] - p[1], p[3] - p[2]]
        l = [max(np.linalg.norm(v), 1e-9) for v in e]
        if l[1] < short and l[0] > .8 * l[1] and l[2] > .8 * l[1]:
            bend = lambda a, b: np.arccos(np.clip(e[a] @ e[b] / l[a] / l[b], -1, 1))
            if min(bend(0, 1), bend(1, 2)) > .6 and bend(0, 2) > max(2.1, .8 * (bend(0, 1) + bend(1, 2))):
                k.pop((i + 1) % len(k) if e[0] @ e[1] < 0 else i)
                continue
        i += 1
    return k
