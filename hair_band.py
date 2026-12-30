"""A band worn over the head from ear to ear: found in the side view, cut out of the hair as faces of its own.

One colour cannot show such a hair, so it is painted with the pictures: the hair and the band each as a share of
their own colour, for both to be dyed.
"""
from copy import copy

import numpy as np

from hair_paint import linear, screen
from hair_pixels import away, drop, grown, joined
from hair_tint import LUMA, Tint, filled, painting
from sheet import closed, soft

TALL, WIDE = .7, .45    # a band is longer than this and narrower than this, in units
BENT = .05              # and its edges are gentle curves: how far they may stray, in units


class Band:
    """`edges`: how far ahead the band's back and front edges are at a height, `low`: where it ends, `mask`: its
    pixels in every view, `colour`: as light as its light parts (linear)."""
    def __init__(self, V, side):
        self.V, u = V, V.u
        self.mask, rows = {}, self.followed(side)
        if not rows:            # something else that is worn there
            return
        rows, first, last = rows
        self.edges = [np.polyfit(rows + .5, v, 2) for v in (first, last)]
        self.stray = max(np.median(np.abs(np.polyval(c, rows + .5) - v)) for c, v in zip(self.edges, (first, last)))
        self.wide = np.median(last - first)
        y, x = np.mgrid[:side.shape[0], :side.shape[1]] + .5
        self.mask = {"side": self.inside(np.stack([x, y, x - V.W], -1)) & V.on["side"] & (y > rows.min())}
        front = V.mask["front"] & ~V.plain["front"]         # there it is a strip in the hair that is no hair
        front[int(self.low):] = False
        self.mask["front"] = drop(front, .05 * u * u)
        c = np.concatenate([linear(V.pic[k])[away(m, 5) > 1.5] for k, m in self.mask.items()])
        light = c @ LUMA
        self.colour = np.median(c[light >= np.percentile(light, 70)], 0)

    def followed(self, side):
        """The band's rows, and how far ahead its back and front edges are in each: from the middle of what is known
        of it up and down for as long as it is lighter than the hair beside it, also into the shade."""
        light = soft(linear(self.V.pic["side"]) @ LUMA, .5)
        y, x = np.nonzero(side)
        start = int(np.sort(y)[len(y) // 2])
        usual = float((y == start).sum())
        out = {}
        for way, end in ((1, int(self.V.chin)), (-1, y.min() - 1)):
            middle, step, missed = x[y == start].mean(), 0., 0
            for r in range(start, end, way):
                near = light[r] > .5 * light[r, int(middle)]
                a = b = int(middle)
                while a > 0 and near[a - 1]:
                    a -= 1
                while b < len(near) - 1 and near[b + 1]:
                    b += 1
                if not .6 < (b + 1 - a) / usual < 1.4:
                    middle, missed = middle + step, missed + 1
                    if missed > .06 * self.V.u:
                        break
                    continue
                new = (a + b) / 2
                step, middle, missed = .8 * step + .2 * np.clip(new - middle, -2, 2) if out else 0., new, 0
                out[r] = a - self.V.W, b + 1 - self.V.W
        rows = np.array(sorted(out))
        if len(rows) < .5 * TALL * self.V.u:
            return None
        r, (a, b) = rows[-1], np.add(out[rows[-1]], self.V.W)
        while r + 1 < self.V.chin and light[r + 1, int((a + b) / 2)] > .5 * light[rows[-1], int((a + b) / 2)]:      # beside the ear
            r += 1
        self.low = r + 1.
        return rows, *np.array([out[r] for r in rows], float).T

    def like(self):
        u = self.V.u
        return bool(self.mask) and (self.mask["side"].any(1).sum() > TALL * u and self.wide < WIDE * u and self.stray < BENT * u
                and self.mask["front"].sum() > (.2 * u) ** 2)

    def inside(self, q, by=0):
        """Which points lie between its edges, or not farther from them than `by`."""
        back, front = (np.polyval(c, q[..., 1]) for c in self.edges)
        return (q[..., 2] > back - by) & (q[..., 2] < front + by) & (q[..., 1] < self.low + by)

    def cut(self, x, t):
        """A mesh with new edges along those of the band: (points, triangles, whether each is of the band)."""
        u = self.V.u
        for i in (0, 1, 2):
            s = self.low - x[:, 1] if i == 2 else x[:, 2] - np.polyval(self.edges[i], x[:, 1])
            x, t = divided(x, t, s, .02 * u, (lambda q: self.inside(q, .03 * u)) if i == 2 else lambda q: q[1] < self.low + .03 * u)
        return x, t, self.inside(x[t].mean(1))


def found(V):
    """The band in the hair of the pictures, or None."""
    u, seed = V.u, V.worn["side"]
    if seed.sum() < (.35 * u) ** 2:
        return None
    side = joined(closed(seed, 2), seed)
    band = Band(V, side)
    return band if band.like() else None


def divided(x, t, s, least, there):
    """A mesh cut where s, a number for every point, is zero, on the edges that cross at a place where `there` says
    so. Points nearer than `least` count as on the cut."""
    s = np.where(np.abs(s) < least, 0, s)
    new, points, out = {}, list(x), []

    def between(a, b):
        key = (min(a, b), max(a, b))
        if key not in new:
            a, b = key
            q = x[a] + s[a] / (s[a] - s[b]) * (x[b] - x[a]) if s[a] * s[b] < 0 else None
            new[key] = None
            if q is not None and there(q):
                new[key] = len(points)
                points.append(q)
        return new[key]

    for f in t.tolist():
        cuts = [between(f[i], f[(i + 1) % 3]) for i in range(3)]
        n = sum(c is not None for c in cuts)
        if not n:
            out.append(f)
            continue
        i = next(i for i in range(3) if cuts[i] is not None and (n == 1 or cuts[i - 1] is not None))
        a, b, c = f[i:] + f[:i]
        p, q = cuts[i], cuts[i - 1]
        if n == 1:
            out += [(a, p, c), (p, b, c)]
        elif np.linalg.norm(x[c] - points[p]) < np.linalg.norm(x[b] - points[q]):
            out += [(a, p, q), (p, b, c), (p, c, q)]
        else:
            out += [(a, p, q), (p, b, q), (b, c, q)]
    return np.array(points), np.array(out)


class Colours(Tint):
    """The colours as the pictures have them, light and shade too: of the hair without the band, or of the band."""
    def __init__(self, H, band, of_band, colour=None):
        base = Tint(H)
        self.__dict__.update(copy(base).__dict__)
        V, u, self.pic, self.sure, self.unit = H.V, H.V.u, {}, {}, band.colour if of_band else colour
        for k, m in V.mask.items():
            its = band.mask.get(k, m & False)
            own = its if of_band else m & V.plain[k] & ~grown(its, 2) & ~V.skinny[k]
            own = away(own, .1 * u) > 1.3
            self.pic[k] = filled(linear(V.pic[k]), own, .6 * u) if own.any() else np.tile(band.colour, (*m.shape, 1))
            self.sure[k] = soft(own.astype(float), 1)

    def look(self, p, n, exact=4.):
        """As in Tint, but as a share of the region's own colour."""
        # The pictures have their light and shade already: what turns down gets less of the light that is to come
        return super().look(p, n, exact) / self.unit / (.75 - .25 * n[:, 1:2])


def painted(H, band, colour, x, t):
    """An object's points, triangles and their regions, and its painting (see hair_tint.painting), in shares."""
    x, t, on = band.cut(x, t)
    image, uv = painting(Colours(H, band, False, colour), x, t, (Colours(H, band, True), on))
    return x, t, ["hair_band" if b else "hair" for b in on], (screen(image), uv)
