"""What hangs from the hair of the head: a tail or a braid behind it, with what holds it, and the locks before
the ears.
"""
import numpy as np

from hair_loft import Strand, follow, lofted, ramp, rings_body, runs, strands_of
from hair_pixels import away, drop, labels
from sheet import blur, closed, feature, opened, soft

# How finely the main strand of a tail, the strands that stand off from it, and a lock before the ear are made:
# corners of a ring, how closely the pictures are followed (in units), and rings at most
FLAT = {"tail": (8, .07, 12), "strand": (5, .05, 6), "lock": (6, .055, 11)}
FINE = {"tail": (12, .035, 22), "strand": (8, .03, 14), "lock": (10, .03, 18)}
SHORT = .3              # before long loose hair a lock reaches so far below the chin at least, in units
MIXED = 35              # a colour this near to the ones between the hair's and the ground's is a mixture of them


def falls(H, share=.5):
    """Whether the hair on the back hangs as wide as the head's hair (it falls) or is gathered into something
    narrow (a tail)."""
    V, S, P, u = H.V, H.S, H.P, H.u
    a, b = int(P.root + .2 * u), int(min(P.root + 1.2 * u, np.nonzero(P.nape.any(1))[0][-1]))
    wide = lambda m: [np.ptp(np.nonzero(q)[0]) / 2 for q in m[a:b + 1] if q.any()] or [0.]
    head = S.hx[(S.rows > V.iris - u) & (S.rows < V.iris)].mean()
    if "back" in V.mask:
        return np.median(wide(V.mask["back"])) / head > share
    # Without a picture of the back: what the front view shows beside the neck, and how deep it hangs
    front = [np.ptp(np.nonzero(q)[0]) / 2 if q.any() else 0 for q in V.mask["front"][a:b + 1]]
    return min(np.median(front), np.median(wide(P.nape)) * 2.5) / head > share


class Tail:
    """What hangs behind the head, from front to back as the side view has it, across as the back view has it.
    `parts`: its pieces; `band`: what holds it, its `body` and `colour`, or None."""
    def __init__(self, H, flat):
        self.V, self.P, self.S, self.size, V, P = H.V, H.P, H.S, FLAT if flat else FINE, H.V, H.P
        self.u, self.shift, u = V.u, .16 if flat else 0., V.u
        self.parts, self.band, side, back, row = [], None, P.tail["side"], V.mask.get("back"), np.arange(V.R)
        if not side.any():
            return
        # `raw` with the gaps between the strands, else without
        thin = lambda m: ~drop(~(soft(m.astype(float), .5) > .5), .02 * u * u)
        full = lambda m: ~drop(~closed(m, .06 * u), .35 * u * u)
        self.raw = {k: thin(m) for k, m in (("side", side), ("back", back)) if m is not None}
        side = soft((full(side) & (away(~side, .5 * u) < .45 * u)).astype(float), .025 * u) > .5
        self.nape = P.root is not None and P.root > V.chin - .6 * u         # it comes from the nape
        if back is not None:
            crown = np.nonzero(np.isfinite(V.skulls["back"]).any(1))[0][0]
            self.hide = (row > crown - .03 * u) & (row < (P.root - 1. * u if self.nape else V.chin + .45 * u))
            back = soft(full(back).astype(float), .025 * u) > .5
        self.back = back
        lab = labels(side)
        n = np.bincount(lab.ravel())
        n[0] = 0
        for i in np.argsort(-n):
            if n[i] < .12 * u * u:
                break
            self.one(lab == i)
        if flat:
            self.find_band()

    def across(self, rows, z0, z1):
        """The first and the last column across for rows of the main strand."""
        u, W, a, b = self.u, self.V.W, np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        if self.back is not None:
            for j, r in enumerate(rows.astype(int)):
                q = [e for e in runs(self.back[r]) if e[1] - e[0] > 2 and e[0] - W < .35 * u and e[1] - W > -.35 * u]
                if q and not self.hide[r]:
                    e = max(q, key=lambda e: e[1] - e[0])
                    a[j], b[j] = W - e[1], W - e[0]
        ok = ~np.isnan(a)
        if not ok.any():
            r = np.minimum((z1 - z0) / 2, .85 * u)
            return -r, r
        # Hidden by the head: running evenly from what shows above to what shows below
        return np.interp(rows, rows[ok], a[ok]), np.interp(rows, rows[ok], b[ok])

    def one(self, m):
        """A tail from one spot of the side view: its main strand, and those that stand off from it."""
        u, W, row = self.u, self.V.W, np.arange(self.V.R)[:, None]
        main = strands_of(m, W, u)
        if not main:
            return
        rows, z0, z1 = main[0].rows, main[0].lo, main[0].hi
        if (m & self.P.bun).sum() > .5 * m.sum():               # a bun is rooted in the hair of the head
            z = np.interp(rows, self.S.rows, self.S.zm - self.S.hb) + .15 * u
            z1 = np.where(rows > rows[0] + .3 * (rows[-1] - rows[0]), np.maximum(z1, z), z1)
        root = self.nape and abs(rows[0] - self.P.root) < .35 * u
        long = rows[-1] - rows[0] > 2.5 * u
        x0, x1 = self.across(rows, z0, z1) if long or root else (-(z1 - z0) / 2, (z1 - z0) / 2)
        whole = box = x0, x1, z0, z1
        if long:
            box = [ramp(v, rows, u, out) for v, out in zip(whole, (-1, 1, -1, 1))]
        sides, tol, most = self.size["tail"]
        if root:
            self.parts.append(lofted(*self.stem(rows, *box), u, tol, sides, most + 2, "in", shift=self.shift))
        else:
            self.parts.append(lofted(rows, box, u, tol, sides, most, shift=self.shift))
        if not long:
            return
        low = row > rows[0] + .5 * (rows[-1] - rows[0])
        side, back = strands_of(self.raw["side"] & (away(~m, .1 * u) < .06 * u) & low, W, u)[1:], []
        if self.back is not None:
            low = ~self.hide[:, None] & (row > self.V.chin + .45 * u)
            back = strands_of(self.raw["back"] & (away(~self.back, .1 * u) < .06 * u) & low, W, u)[1:]
        sides, tol, most = self.size["strand"]
        made = []
        for s in back:
            s = Strand(s.rows, -s.hi, -s.lo)
            twin = min((q for q in side if abs(q.end - s.end) < .5 * u), key=lambda q: abs(q.end - s.end), default=None)
            made.append(twin)
            self.parts.append(lofted(*self.back_strand(s, twin, rows, whole, box), u, tol, sides, most, "in", .1))
        for s in side:
            if s not in made:
                self.parts.append(lofted(*self.side_strand(s, rows, whole, box), u, tol, sides, most, "in", .1))

    def way(self, s, rows):
        """The rows of a strand, from inside the tail on; which of them lie above the place where it leaves the
        tail; and how far on the way to it they are."""
        r = np.arange(max(s.top - 1.4 * self.u, rows[0] + .3 * self.u), s.end + .5)
        return r, r < s.top, np.clip((r - r[0]) / max(s.top - r[0], 1), 0, 1)

    def back_strand(self, s, twin, rows, whole, box):
        """A strand that stands off to one side as seen from behind: along the outside of the tail, as deep as the
        strand of the side view that ends at the same height (twin), if there is one. Rows and box."""
        u, (r, over, t) = self.u, self.way(s, rows)
        a, b = s.at(r)
        at = lambda v, q=r: np.interp(q, rows, v)
        wide = (s.hi[0] - s.lo[0]) * t + .04 * u
        if (s.lo[0] + s.hi[0]) / 2 < at((box[0] + box[1]) / 2, s.top):
            a = np.where(over, at(whole[0]), a)
            b = np.where(over, np.maximum(np.minimum(at(box[0]) + .1 * u, a + wide + .3 * u), a + wide), b)
        else:
            b = np.where(over, at(whole[1]), b)
            a = np.where(over, np.minimum(np.maximum(at(box[1]) - .1 * u, b - wide - .3 * u), b - wide), a)
        z0, z1 = (at(v, np.minimum(r, s.top + .15 * u)) for v in whole[2:])
        half, middle = (z1 - z0) * (.06 + .3 * np.clip(1.6 * t, 0, 1)), z0 * .42 + z1 * .58
        c, d = middle - half, middle + half
        if twin is not None:
            first = max(twin.top, s.top) if twin.top < s.end else twin.top
            e, f = twin.at(np.interp(r, [r[0], s.top, s.end], [r[0], first, twin.end]))
            g = np.clip((r - (s.top - .5 * u)) / (.5 * u), 0, 1)
            c, d = c * (1 - g) + e * g, d * (1 - g) + f * g
        else:
            less = half * .5 * np.clip((r - s.top) / max(s.end - s.top, 1), 0, 1)
            c, d = c + less, d - less
        # No deeper than it is wide, and thin at its end
        half = np.minimum((d - c) / 2, np.where(over, 9e9, .75 * np.maximum(b - a, 0) + .02 * u))
        half = np.minimum(half, half.max() * np.clip((s.end - r) / (1.1 * u), 0, 1) ** .8 + .02 * u)
        return r, (a, b, (c + d) / 2 - half, (c + d) / 2 + half)

    def side_strand(self, s, rows, whole, box):
        """A strand that stands off ahead or behind as seen from the side, in the middle across. Rows and box."""
        u, (r, over, t) = self.u, self.way(s, rows)
        c, d = s.at(r)
        x0, x1, z0, z1 = box
        wide = (s.hi[0] - s.lo[0]) * t + .04 * u
        if (s.lo[0] + s.hi[0]) / 2 > np.interp(s.top, rows, (z0 + z1) / 2):
            d = np.where(over, np.interp(r, rows, whole[3]), d)
            c = np.where(over, d - wide - .08 * u, c)
        else:
            c = np.where(over, np.interp(r, rows, whole[2]), c)
            d = np.where(over, c + wide + .08 * u, d)
        middle = np.interp(r, rows, (x0 + x1) / 2)
        half = np.interp(r, rows, (x1 - x0) / 2) * (.12 + .43 * np.clip(1.6 * t, 0, 1))
        half = np.where(over, half, np.minimum(half, np.maximum(d - c, .1 * u)))
        return r, (middle - half, middle + half, c, d)

    def stem(self, rows, x0, x1, z0, z1):
        """A tail from the nape begins inside the hair of the head and comes out of it slowly. Rows and box."""
        u, m = self.u, self.V.mask["side"]
        up = np.arange(max(rows[0] - .8 * u, 1), rows[0])
        t = (up - up[0]) / (rows[0] - up[0])
        back = np.array([np.nonzero(q)[0][0] - self.V.W if q.any() else np.nan for q in m[up.astype(int)]])
        ok, into = ~np.isnan(back), (.3 * (1 - t) ** 1.5 + .08) * u
        c = (np.interp(up, up[ok], back[ok]) if ok.any() else np.full(len(up), z0[0])) + into
        d = np.maximum(np.full(len(up), z1[0]), c + .3 * u)
        a, b = self.across(up, c, d) if self.back is not None else (np.full(len(up), x[0]) for x in (x0, x1))
        g = np.clip((t - .6) / .4, 0, 1)
        a, b, c = ((v * (1 - g) + end * g) for v, end in ((a + into, x0[0] + .08 * u), (b - into, x1[0] - .08 * u),
                                                          (c, z0[0] + .08 * u)))
        g = .08 * u * np.clip(1 - (rows - rows[0]) / (.35 * u), 0, 1)
        return np.concatenate([up, rows]), [np.concatenate(v) for v in ((a, x0 + g), (b, x1 - g), (c, z0 + g), (d, z1))]

    def find_band(self):
        """What holds the tail: something that is not hair between the tail and the head in the side view."""
        V, u, W, k, tail, row = self.V, self.u, self.V.W, "side", self.P.tail["side"], np.arange(self.V.R)[:, None]
        f, near = feature(V.pic[k]), lambda q: away(~q, .3 * u) < .28 * u
        m = (V.on[k] & ~V.mask[k] & near(tail) & near(V.mask[k] & ~tail) & (row < V.chin)
             & (np.arange(2 * W)[None] - W < V.q["ear_z"] - .2 * u))
        m &= np.sqrt(((f - np.median(f[V.mask[k]], 0)) ** 2).sum(-1)) > .16
        m = drop(opened(m, .025 * u), .02 * u * u)
        if not m.any():
            return
        lab = labels(m)
        n = np.bincount(lab.ravel())
        n[0] = 0
        m = lab == n.argmax()
        # Its length and its thickness along and across the way it lies
        p = np.argwhere(m)[:, ::-1] + .5 - (W, 0)
        c = p.mean(0)
        across, along = np.linalg.eigh(np.cov((p - c).T))[1].T
        long, thick = np.percentile(np.abs((p - c) @ along), 97), np.percentile(np.abs((p - c) @ across), 95)
        if long < .12 * u or long > 1. * u or np.percentile(away(V.on[k], .3 * u)[m], 60) < .07 * u:
            return
        inner = away(m, 5)
        colours = V.pic[k][m & (inner > min(2., inner.max() - .1))]
        colour = np.median(colours[colours.sum(1) >= np.median(colours.sum(1))], 0)
        # Pixels with some of the ground and some of the hair in them are no band
        ground, hair = (np.median(V.pic[k][q], 0) for q in (~V.on[k], V.mask[k]))
        t = np.clip((colour - hair) @ (ground - hair) / max(((ground - hair) ** 2).sum(), 1), 0, 1)
        if t > .1 and np.linalg.norm(hair * (1 - t) + ground * t - colour) < MIXED:
            return
        # Nor is what looks like the darkest places of the hair itself: that is its shadow
        seen = V.pic[k][V.mask[k]]
        dark = np.median(seen[seen.mean(-1) <= np.percentile(seen.mean(-1), 10)], 0)
        if np.linalg.norm(dark - colour) < MIXED:
            return
        # As far across as the front view shows its colour in these rows
        half = long * 1.04
        like = np.sqrt(((feature(V.pic["front"]) - feature(colour[None, None])[0, 0]) ** 2).sum(-1)) < .2
        like &= V.on["front"] & (row > c[1] - long * 1.3) & (row < c[1] + long)
        like &= row < V.body[np.unique(V.bald)][:, 1].min() + .1 * u
        x = np.nonzero(opened(like, 1.).any(0))[0]
        if len(x) > 4:
            half = np.clip(max(abs(x[0] - W), abs(x[-1] - W)) * 1.02, .6 * half, 1.4 * half)
        n = 8 if self.size is FLAT else 14
        a, rings = (np.arange(n) + .5) * 2 * np.pi / n, []
        for d, g in ((-1, .8), (-1, 1.), (1, 1.), (1, .8)):
            o = c + across * thick * d
            rings.append(np.stack([np.sin(a) * half * g, o[1] + along[1] * np.cos(a) * long * g,
                                   o[0] + along[0] * np.cos(a) * long * g], 1))
        self.band = {"body": rings_body(rings), "colour": colour}


def soft_line(v, s):
    """A line of numbers evened out."""
    return blur(np.asarray(v, float)[:, None], s, 0)[:, 0]


class Locks:
    """Locks before the ears that hang below the chin: across from the front view, front to back from the side
    view. `parts`: the pieces; `sides`: the sides (1, -1) that have one."""
    def __init__(self, H, flat, start=-.1, least=.95, loose=False):
        """start: where flat ones begin, below the eyes; least: how far below the chin one has to reach; loose: long hair is
        seen behind them, so that only the side view tells where they end."""
        V, u, W, self.V, self.parts, self.sides = H.V, H.u, H.V.W, H.V, [], []
        chin, x = int(V.chin + .06 * u), np.arange(2 * W) + .5 - W
        ahead = V.mask["side"] & ~H.P.tail["side"] & (x > V.q["ear_z"] - .25 * u)
        r = [q for q in runs(ahead[chin]) if q[1] - q[0] > .06 * u]
        if not r:
            return
        r = max(r, key=lambda q: q[1])
        if r[1] - r[0] > 1.1 * u:           # a curtain all round
            return
        depth = self.both(ahead, chin, (r[0] + r[1]) // 2)
        for sx in (1, -1):
            m = V.mask["front"][:, ::sx] & (x > .12 * u)
            r = [q for q in runs(m[chin]) if q[1] - q[0] > .05 * u]
            if not r:
                continue
            r = max(r, key=lambda q: q[1] - q[0])
            box = [*self.both(m, chin, (r[0] + r[1]) // 2), *depth]
            end = max(int(np.nonzero(~np.isnan(v))[0][-1]) for v in ((box[2],) if loose else (box[0], box[2])))
            if end < V.chin + (SHORT if loose else least) * u:
                continue
            rows = np.arange(int(V.iris + start * u) if flat else int(V.chin - .3 * u), end + 1)
            a, b, c, d = (self.whole(v[rows]) for v in box)
            if loose:           # beside the face, no wider than it is deep
                cheek = [q[0] for row in m[int(V.chin - .5 * u):int(V.chin - .1 * u)] if (q := np.nonzero(row)[0]).size]
                a = np.full(len(rows), (np.median(cheek) if cheek else W + .8 * u) - W)
                b = a + 1.3 * np.maximum(soft_line(d - c, .15 * u), .1 * u)
            if not flat:        # beside the cheek it lies inside the hair of the head and comes out of it at the chin
                k = np.clip((rows - rows[0]) / max(V.chin - .1 * u - rows[0], 1), 0, 1)
                g = np.minimum((.16 * (1 - k) + .02 * (k < 1)) * u, .3 * np.minimum(b - a, d - c))
                a, b, c, d = a + g, b - g, c + g, d - 1.4 * g
            if sx < 0:
                a, b = -b, -a
            sides, tol, most = (FLAT if flat else FINE)["lock"]
            most += (6 if flat else 8) * (end >= V.chin + 1.8 * u)
            self.parts.append(lofted(rows + .5, (a, b, c, d), u, tol, sides, most, "in", .2, .03))
            self.sides.append(sx)

    def both(self, m, y, x):
        """The run of a mask that has the place (y, x), followed down and up: first and last column of every row."""
        W, row = self.V.W, np.arange(len(m))
        part = labels(m & (row[:, None] >= y))
        down = follow(part == part[y, x], y, W)
        m = m.copy()
        a, b = next(e for e in runs(m[y]) if e[0] <= x < e[1])
        m[y] = (np.arange(m.shape[1]) >= a) & (np.arange(m.shape[1]) < b)
        return [np.where(row < y, u, d) for u, d in zip(follow(m, y, W, -1), down)]

    @staticmethod
    def whole(v):
        """Unknown rows go on with what was last seen."""
        ok = np.nonzero(~np.isnan(v))[0]
        return np.interp(np.arange(len(v)), ok, v[ok]) if len(ok) else np.zeros(len(v))
