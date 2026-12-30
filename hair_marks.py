"""Hair made as the face is: marks are set on the pictures first, then a whole surface is laid through them.

    Seen     a view of the head with every pixel sorted: hair, something worn, skin, or ground
    Head     the bald head of the character's body, seen from a point inside it: every place of it is a direction
    Marks    what is read off the pictures, a few dozen points:
                 hairline    where the hair ends, all round the head
                 thick       how far the hair stands off the head, along its outline in every view
                 bun         middle and size of a knot of hair that stands off it
                 worn        the corners of the outline of a cap or a hat, and its edges in the side view
    Marked   the pieces laid through the marks: a cap of hair, a ball, and the cap that is worn, each closed by
             itself and painted with nothing but its own pixels of the pictures

Points are (across, row, ahead) in pixels of the front view, rows downwards; `u` is the distance from the eyes to
the chin. A direction is (turn, fall): the turn round the head from the front (0) over the side (90) to the back
(180), and the fall from the crown (0) downwards, in degrees.
"""
import numpy as np

from hair_pixels import away, bilinear, borders, drop, grown, joined, labels, near, nearest_of, nearest_surface, simple, without_holes
from hair_paint import linear, screen
from hair_plane import filling
from hair_tint import filled, painting
from sheet import closed, feature, opened, soft

AROUND = 120            # directions round the head in which the hair's edge is looked for
DEEP = 140              # degrees from the crown: there the neck begins
THIN = .035             # hair stands off the head by this at least, in units
BUN = .3                # a knot stands off the hair round it by this at least, in units
WORN = .1               # something worn covers this much of a view at least, in units squared
HAIR, CLOTH, SKIN = 0, 1, 2


def turned(v):
    """Numbers of the turns 0..360 as a function of any turn."""
    at = np.arange(len(v) + 1) * 360 / len(v)
    return lambda a: np.interp(np.mod(a, 360), at, np.append(v, v[0]))


def carried(v):
    """A row of numbers with its gaps (nan) closed by straight lines; it closes on itself."""
    ok = np.isfinite(v)
    if not ok.any():
        return v
    n, i = len(v), np.nonzero(ok)[0]
    return np.interp(np.arange(n), np.concatenate([i - n, i, i + n]), np.tile(v[i], 3))


def even(v, r):
    """A row of numbers that closes on itself, smoothed over r of them to each side."""
    w = np.exp(-.5 * (np.arange(-3 * r, 3 * r + 1) / max(r, 1e-6)) ** 2)
    return np.convolve(np.pad(v, 3 * r, "wrap"), w / w.sum(), "valid") if r else v


class Seen:
    """The head in one view. `what`: every pixel's kind, `on`: how much of it is the figure and not the ground,
    `pic`: its colours without the ground's light."""
    def __init__(self, q, v):
        u, k = q["u"], v["k"]
        self.name, self.k, self.sign, self.u = v["name"], k, v["sign"], u
        r = 3.4 * u
        x0, x1 = max(int((v["zero"] - r) / k), 0), min(int((v["zero"] + r) / k), v["on"].shape[1])
        cut = np.s_[:int((q["chin"] + 1.2 * u) / k), x0:x1]
        self.zero, on, a = v["zero"] - x0 * k, v["on"][cut], v["a"][cut].astype(float)
        h, w = on.shape
        self.y, self.x = np.broadcast_to(((np.arange(h) + .5) * k)[:, None], (h, w)), np.broadcast_to(
            self.sign * ((np.arange(w) + .5) * k - self.zero), (h, w))
        self.pic, self.on = a, on.astype(float)
        if not on.all():                # the ground shines through the outermost pixels
            deep = away(np.pad(on, ((1, 0), (0, 0))), 7)[1:]        # the picture may end right above the head
            ground, rim = np.median(a[~on], 0), on & (deep <= 4.5)
            over = lambda c: c[..., int(ground.argmax())] - np.delete(c, int(ground.argmax()), -1).max(-1)
            if over(ground) > 90:       # a studio's green: how green a pixel is tells how much of it is ground
                self.on[rim] = 1 - np.clip(over(a[rim]) / over(ground), 0, 1)
            elif rim.any() and (on & ~rim).any():
                d = a.reshape(-1, 3)[nearest_of(on & ~rim, rim)[rim]] - ground
                far = (d ** 2).sum(1)
                self.on[rim] = np.where(far > 45 ** 2, np.clip(((a[rim] - ground) * d).sum(1) / np.maximum(far, 1), 0, 1), 1)
            some = rim & (self.on > .5)
            self.pic = a.copy()
            self.pic[some] = np.clip(ground + (a[some] - ground) / self.on[some][:, None], 0, 255)
            if over(ground) > 90:
                g, c = int(ground.argmax()), self.pic[rim]
                c[:, g] = np.minimum(c[:, g], np.delete(c, g, 1).max(1))
                self.pic[rim] = c
            none = grown(on, 3) & ~(on & (self.on > .5))
            self.pic[none] = self.pic.reshape(-1, 3)[nearest_of(on & (self.on > .5) & (deep < 6.5), none)[none]]
        self.sort(q)

    def at(self, field, across, row):
        """What a picture of this view shows at some places."""
        return bilinear(field, row / self.k - .5, (across * self.sign + self.zero) / self.k - .5)

    def sort(self, q):
        """Every pixel goes to the colours it is most like; then what cannot be is put right."""
        u, k, on = self.u, self.k, self.on > .5
        px, y, x = u / k, self.y, self.x
        F = feature(soft(self.pic, .5)).reshape(-1, 3)
        groups, kept = q["groups"], q["kept"]
        H, S = groups[kept], q["skin"]
        like = lambda f: shaded(f, H)
        rest = [i for i in range(len(groups)) if i not in kept and near(groups[i:i + 1], S)[0] > .12
                and like(groups[i:i + 1])[0] > .3]
        above = on & (y < q["iris"] + .2 * u)
        cost = [like(F), near(F, S, .75)]
        if q["hat"] and rest:
            d = ((F[above.ravel()][:, None] - groups[rest][None]) ** 2).sum(-1)
            own = np.sqrt(d.min(1)) < np.minimum(cost[0], cost[1])[above.ravel()]
            share = np.bincount(d.argmin(1)[own], minlength=len(rest))
            rest = [r for r, s in zip(rest, share) if s > .1 * share.max() > 0]
        else:
            rest = []
        cost.insert(1, near(F, groups[rest]) if rest else np.full(len(F), 9.))
        cost = np.stack([soft(np.minimum(c, 9).reshape(on.shape), .5) for c in cost], -1)
        what = np.where(on, cost.argmin(-1), -1)
        # What is worn: large spots that reach above the eyes, with the lines and seams on them
        worn = closed(drop(what == CLOTH, (.12 * px) ** 2), .07 * px) & on
        worn = joined(worn, (what == CLOTH) & (y < q["iris"] - .2 * u))
        worn = opened(worn, .05 * px)
        if (worn & (y < q["iris"])).sum() < WORN * px * px:
            worn &= False
        # Skin hangs together with the face; the hair with what lies on top of the head and behind it
        face = np.abs(x) < .5 * u if self.name != "side" else (x > 0)
        skin = (what == SKIN) & ~worn
        if self.name == "back":
            skin = opened(skin, .05 * px)
        else:
            skin = joined(opened(skin, .03 * px), face & (y > q["iris"]) & (y < q["chin"]))
        hair = on & ~worn & ((what == HAIR) | (what == CLOTH) & (y < q["chin"]))
        hair = opened(hair, .03 * px)
        seed = (y < q["iris"] - .9 * u) if self.name != "back" else (y < q["iris"])
        if self.name == "side":
            seed = seed | (y < q["iris"]) & (x < q["ear_z"] - .3 * u)
        hair = joined(hair, hair & seed)
        if self.name != "back":         # brows and lashes are none
            hair &= ~((y > q["iris"] - .45 * u) & (np.abs(x) < .6 * u if self.name == "front" else x > q["ear_z"] + .75 * u))
        hole = without_holes(hair) & ~hair & ~worn
        hair |= hole & ~drop(hole, (.18 * px) ** 2)
        if worn.any():                  # the trim at the edge of what is worn, whatever its colour
            left = on & ~worn & ~hair & ~skin & (y < q["iris"] + .2 * u)
            worn |= left & (away(~worn, .25 * px) < .2 * px)
            bulk = opened(hair, .06 * px)
            main = joined(hair & (bulk | (away(~bulk, .1 * px) < .05 * px)), bulk & seed)
            worn |= hair & ~main & ~grown(on & ~worn & ~hair, .06 * px) & (away(~worn, .25 * px) < .2 * px)
            hair &= ~worn
        self.what = np.where(worn, CLOTH, np.where(hair, HAIR, np.where(on, SKIN, -1)))
        self.hair = soft(hair.astype(float), .7)

    def ray(self, middle, fall, side, reach):
        """The outline seen from `middle` (across, row) towards the fall of either side (1, -1): how far out it lies,
        and which kind of pixel is there."""
        a, r = np.radians(fall), np.arange(reach, 0, -.25)
        px, py = middle[0] + side * np.sin(a) * r, middle[1] - np.cos(a) * r
        there = self.at(self.on, px, py) * ((py > 0) & (py < self.on.shape[0] * self.k)) > .5
        if not there.any():
            return np.nan, -1
        i, (h, w) = int(there.argmax()), self.what.shape
        c = self.what[np.clip((py / self.k).astype(int), 0, h - 1), np.clip(((px * self.sign + self.zero) / self.k).astype(int), 0, w - 1)]
        j = min(i + int(.06 * self.u / .25), len(r) - 1)       # a little farther in: which kind it is
        if c[j] == CLOTH and (c[j:] == HAIR).any():     # the hair comes out from under a cap: so far it reaches at least
            return float(r[j + int((c[j:] == HAIR).argmax())]), CLOTH
        return float(r[i]), int(c[j])


def shaded(f, c):
    """How far colours lie from those of hair: what is darker still is its shade, and has hardly any tone."""
    d = f[:, None] - c[None]
    d[..., 2] *= np.where(d[..., 2] < 0, .45, 1)
    d[..., :2] *= np.clip(1 + (f[:, None, 2:] + .7) / .9, .3, 1)
    return np.sqrt((d ** 2).sum(-1).min(1))


class Head:
    """The bald head without its ears, seen from a point inside it."""
    def __init__(self, q):
        u, p, t = q["u"], q["body"], q["tris"]
        top, wide = q["ear"]["top"], q["ear"]["outer"]
        ear = (np.abs(p[:, 0]) > top[0] * .98) & (p[:, 1] < q["chin"]) & (p[:, 1] > min(top[1], wide[1]) - .1 * u)
        near = (p[:, 1] < q["chin"] + .8 * u) & (np.abs(p[:, 0]) < 1.6 * u)
        self.u, self.t = u, t[near[t].all(1) & ~ear[t].any(1)]
        # The ears as the side view sees them, on a grid of half pixels
        f, self.left = t[near[t].all(1) & ear[t].any(1) & (p[t][:, :, 0].mean(1) > 0)], p[:, 2].min()
        size = int(2 * (q["chin"] + u)), int(2 * np.ptp(p[:, 2])) + 2
        stands = p[:, 0] > self.beside(p, t, ear, near)
        m = np.isfinite(nearest_surface(2 * (p[:, 2] - self.left), 2 * p[:, 1], p[:, 0], f[stands[f].any(1)], size))
        self.ear = away(~m, .5 * u) / 2 - away(m, .5 * u) / 2
        head = p[(p[:, 1] < q["iris"]) & (p[:, 1] > q["iris"] - .6 * u) & ~ear]
        self.middle = np.array([0, q["iris"] - .15 * u, (head[:, 2].min() + head[:, 2].max()) / 2])
        self.p = p
        # Every five degrees round it and every two and a half downwards, and what lies between
        a, e = np.arange(0, 360, 5.), np.arange(0, DEEP + .1, 2.5)
        r = self.cast(way(a[:, None], e[None]).reshape(-1, 3)).reshape(len(a), -1)
        r = np.stack([carried(v) for v in r.T], 1)      # the ears left holes
        r = np.stack([turned(v)(np.arange(AROUND) * 360 / AROUND) for v in r.T], 1)
        self.r = np.stack([np.interp(np.arange(DEEP + 1), e, v) for v in r])
        d = way(np.arange(AROUND)[:, None] * 360 / AROUND, np.arange(DEEP + 1)[None]) * self.r[..., None]
        self.flat = {k: (np.degrees(np.arctan2(d[..., k], -d[..., 1])), np.hypot(d[..., k], d[..., 1])) for k in (0, 2)}

    def beside(self, p, t, ear, near):
        """How far to the side the head reaches where its ears begin."""
        rim = np.unique(t[near[t].all(1) & ear[t].any(1) & ~ear[t].all(1)])
        rim = rim[~ear[rim] & (p[rim, 0] > 0)]
        return p[rim, 0].max() + .02 * self.u if len(rim) else np.inf

    def from_ear(self, p):
        """How far places lie from the ears as seen from the side; less than 0 behind them."""
        return bilinear(self.ear, 2 * p[..., 1] - .5, 2 * (p[..., 2] - self.left) - .5)

    def cast(self, d):
        """How far the head reaches towards the directions d; nan where nothing is met."""
        a, b, c = (self.p[self.t[:, i]] - self.middle for i in range(3))
        n = np.cross(b - a, c - a)
        out = np.full(len(d), np.nan)
        for i in range(0, len(d), 1500):
            w = d[i:i + 1500]
            down = w @ n.T
            far = (a * n).sum(1) / np.where(np.abs(down) < 1e-9, 1e-9, down)
            ok = far > 0
            for s, e in ((a, b), (b, c), (c, a)):
                g = np.cross(s, e)
                ok &= (w @ g.T) * np.sign((s * n).sum(1)) >= -1e-6 * np.linalg.norm(g, axis=1)
            far = np.where(ok, far, -1)
            m = far.max(1)
            out[i:i + 1500] = np.where(m > 0, m, np.nan)
        return out

    def reach(self, turn, fall):
        """The same between the directions, from what is known."""
        i, j = np.mod(turn, 360) / 360 * AROUND, np.clip(fall, 0, DEEP - .001)
        i0, j0 = i.astype(int) % AROUND, j.astype(int)
        f, g, i1 = i - np.floor(i), j - j0, (i0 + 1) % AROUND
        r = self.r
        return (r[i0, j0] * (1 - f) + r[i1, j0] * f) * (1 - g) + (r[i0, j0 + 1] * (1 - f) + r[i1, j0 + 1] * f) * g

    def place(self, turn, fall, off=0.):
        turn, fall = np.broadcast_arrays(np.asarray(turn, float), np.asarray(fall, float))
        return self.middle + way(turn, fall) * (self.reach(turn, fall) + off)[..., None]

    def normal(self, turn, fall, d=4.):
        a = self.place(turn + d, fall) - self.place(turn - d, fall)
        b = self.place(turn, np.minimum(fall + d, DEEP)) - self.place(turn, np.maximum(fall - d, .5))
        n = np.cross(b, a)
        n *= np.sign((n * way(turn, fall)).sum(-1, keepdims=True))
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)

    def outline(self, axis, side, fall):
        """How far the head's own outline lies out in a view (axis 0: from the front, 2: from the side)."""
        at, r = self.flat[axis]
        near = np.abs(at * side - fall) < 2
        return r[near].max() if near.any() else np.nan


def way(turn, fall):
    a, e = np.radians(turn), np.radians(fall)
    a, e = np.broadcast_arrays(a, e)
    return np.stack([np.sin(a) * np.sin(e), -np.cos(e), np.cos(a) * np.sin(e)], -1)


class Marks:
    def __init__(self, q):
        self.q, self.u = q, q["u"]
        self.views = {v["name"]: Seen(q, v) for v in q["views"]}
        self.head = Head(q)
        self.bun = self.knot()
        self.hairline = self.line()
        self.thick = self.outline()
        self.worn = None

    # -------------------------------------------------------------- where the hair ends

    def line(self):
        """The fall at which the hair ends, for every turn round the head: from the crown down to where the views that
        look straight at the skin show skin."""
        H, u, q = self.head, self.u, self.q
        turn, fall = np.arange(AROUND) * 360 / AROUND, np.arange(0, DEEP, 1.)
        a, e = np.meshgrid(turn, fall, indexing="ij")
        p, n = H.place(a, e), H.normal(a, e)
        total, weight = np.zeros(a.shape), np.full(a.shape, 1e-9)
        t, b = q["ear"]["top"], q["ear"]["bottom"]
        for k, v in self.views.items():
            across, face = (p[..., 2], np.abs(n[..., 0])) if k == "side" else (p[..., 0], n[..., 2] * (1 if k == "front" else -1))
            sure = np.clip(face - .1, 0, 1) ** 2 * (v.at(v.on, across, p[..., 1]) > .5)
            worn = soft((v.what == CLOTH).astype(float), .7)
            hair = np.maximum(v.at(v.hair, across, p[..., 1]), v.at(worn, across, p[..., 1]))
            y = p[..., 1]
            if k == "side":             # the ear hides what is behind it
                ear = (y > t[1] - .06 * u) & (y < b[1]) & (np.abs(p[..., 2] - q["ear_z"]) < .3 * u) & (hair < .5)
                sure = sure * ~ear
            if k == "back" and self.bun is not None:
                c, r = self.bun
                sure = sure * (((p[..., 0] - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 > 1)
            total, weight = total + sure * hair, weight + sure
        h = np.where(weight > 1e-3, total / weight, np.nan)
        end = np.full(AROUND, np.nan)
        for i in range(AROUND):
            row, unseen = h[i], False
            for j in range(20, len(fall)):
                if np.isnan(row[j]):
                    unseen = True
                elif row[j] >= .5:
                    unseen = False
                elif unseen:            # it ends somewhere behind the ear
                    break
                elif np.nanmean(row[j:j + 6]) < .5:
                    end[i] = fall[j - 1] + np.clip((row[j - 1] - .5) / max(row[j - 1] - row[j], 1e-6), 0, 1)
                    break
            else:
                end[i] = np.nan if unseen else fall[-1]
        end = carried(end)
        w = np.stack([np.roll(end, s) for s in (-1, 0, 1)])
        return even(np.median(w, 0), 1)

    # -------------------------------------------------------------- how thick it is

    def outline(self):
        """How far the hair stands off the head along its outline: {view and side: [(fall, how far), ...]}; where the
        outline is not the hair's nothing is known."""
        H, out = self.head, {}
        for k, v in self.views.items():
            axis = 2 if k == "side" else 0
            for side in (1, -1):
                marks = []
                for fall in range(0, 126, 5):
                    if fall == 0 and side < 0:
                        continue
                    r, what = v.ray((H.middle[axis], H.middle[1]), fall, side, 3.2 * self.u)
                    own = H.outline(axis, side, fall)
                    if (what == HAIR or what == CLOTH and r > own) and np.isfinite(own) and not self.in_knot(k, side, fall, r):
                        marks.append((fall, max(r - own, THIN * self.u)))
                out[k, side] = marks
        return out

    def in_knot(self, k, side, fall, r):
        if self.bun is None:
            return False
        c, size = self.bun
        axis = 2 if k == "side" else 0
        a = np.radians(fall)
        p = self.head.middle[axis] + side * np.sin(a) * r, self.head.middle[1] - np.cos(a) * r
        return ((p[0] - c[axis]) / (1.15 * size[axis])) ** 2 + ((p[1] - c[1]) / (1.15 * size[1])) ** 2 < 1.1

    def off(self, turn, fall):
        """How far the hair stands off the head in any direction: from the outlines on both sides of it."""
        at = {}
        join = lambda *keys: sorted(m for k in keys for m in self.thick.get(k, []))
        both = lambda s: join(("front", s), ("back", s))
        at[0], at[180] = join(("side", 1)), join(("side", -1))
        at[90], at[270] = both(1), both(-1)
        usual = np.median([m[1] for v in at.values() for m in v]) if any(at.values()) else THIN * self.u
        usual = min(usual, .12 * self.u)
        total = 0
        for a, marks in at.items():
            w = np.clip(np.cos(np.radians(turn - a)), 0, 1) ** 2
            f, d = np.array(marks).T if marks else (np.array([60.]), np.array([usual]))
            total = total + w * np.interp(fall, f, d)
        return total

    # -------------------------------------------------------------- a knot of hair

    def knot(self):
        """(middle, half its size) of a ball of hair that stands off the head, or None: an oval through the marks on
        its outline in the side view, and its width in the view from behind."""
        H, v, u = self.head, self.views["side"], self.u
        px = u / v.k
        c = H.middle
        # The head as the side view sees it, with hair as thick as it is in the middle all round
        depth = nearest_surface((H.p[:, 2] * v.sign + v.zero) / v.k, H.p[:, 1] / v.k, np.abs(H.p[:, 0]), H.t, v.on.shape)
        skull = np.isfinite(depth)
        hair = (v.what == HAIR)
        free = opened(hair & ~grown(skull, .14 * px), .1 * px)
        lab = labels(free)
        best = None
        for i in range(1, lab.max() + 1):
            m = lab == i
            if m.sum() < .1 * px * px:
                continue
            stands = away(~skull, 2 * px)[m].max() / px
            angle = np.degrees(np.arctan2(v.x[m] - c[2], c[1] - v.y[m]))
            span = np.ptp(angle) if np.ptp(angle) < 200 else np.ptp(np.mod(angle, 360))
            if stands > BUN + .14 and span < 95 and (best is None or m.sum() > best.sum()):
                best = m
        if best is None:
            return None
        # Marks on its outline: where the ground or the skin begins, on the side away from the head
        near_it = grown(best, .25 * px) & hair
        edge = near_it & (away(hair | skull | (v.what == CLOTH), 3) < 1.5) & ~skull
        p = np.stack([v.x[edge], v.y[edge]], 1)
        mid, half = oval(p)
        if "back" in self.views:
            b = self.views["back"]
            row = (np.abs(b.y - (mid[1] + .35 * half[1])) < .12 * half[1]) & (b.what == HAIR)
            wide = np.ptp(b.x[row]) / 2 if row.any() else half[1]
        else:
            wide = half[1]
        wide = np.clip(wide, .7 * half.max(), 1.4 * half.max())
        return np.array([0, mid[1], mid[0]]), np.array([wide, half[1], half[0]])


def oval(p):
    """Middle and half the size of the upright oval that lies closest to some points of its outline."""
    c, s = p.mean(0), np.ptp(p, axis=0).max()
    q, w = (p - c) / s, np.ones(len(p))
    for _ in range(12):
        A = np.stack([q[:, 0] ** 2, q[:, 1] ** 2, q[:, 0], q[:, 1]], 1)
        # not flatter than two to three: a pull towards a circle
        k = np.concatenate([A * w[:, None], .25 * np.sqrt(len(q)) * np.array([[1, -1, 0, 0.]])])
        a, b, d, e = np.linalg.lstsq(k, np.concatenate([w, [0]]), rcond=None)[0]
        m = np.array([-d / (2 * a), -e / (2 * b)])
        g = 1 + a * m[0] ** 2 + b * m[1] ** 2
        r = np.sqrt(np.maximum([g / a, g / b], 1e-6))
        miss = np.abs(np.hypot(*((q - m) / r).T) - 1)
        w = 1 / (1 + (miss / .06) ** 2)
    return m * s + c, r * s


# ------------------------------------------------------------------ the pieces

def right_way(x, t):
    """Triangles turned the way hair_fit.outward() takes for outside."""
    a, b, c = (x[t[:, i]] for i in range(3))
    return t if (np.cross(b, c) * a).sum() < 0 else t[:, ::-1]


def skin_of(M, n=44, levels=(.2, .4, .58, .73, .85, .94, 1.)):
    """The cap of hair: from the crown to the marks of the hairline, as thick as the marks of the outline say; its
    edge goes into the head."""
    H, u = M.head, M.u
    fine = np.arange(720) / 2
    line = turned(M.hairline)
    p = H.place(fine, line(fine))
    way_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0, append=p[:1]), axis=1))])
    turn = np.interp(np.arange(n) / n * way_[-1], way_, np.append(fine, 360.))
    end = line(turn)
    x = [H.place(0., 0., M.off(0., 0.))[None]]
    for s in levels:
        fall = end * s
        left = np.radians(end - fall) * H.reach(turn, fall)
        thick = THIN * u + (M.off(turn, fall) - THIN * u) * np.clip(left / (.12 * u), 0, 1) ** .6
        free = np.clip(H.from_ear(H.place(turn, fall)) / (.12 * u), 0, 1)      # the ears lie on the hair
        x.append(H.place(turn, fall, thick * free - .1 * u * (1 - free)))
    x.append(H.place(turn, end, -.1 * u))
    k, i = len(x) - 1, np.arange(n)
    x, j = np.concatenate([*x, H.middle[None]]), (i + 1) % n
    t = [np.stack([i * 0, 1 + i, 1 + j], 1)]
    for r in range(k - 1):
        a, b, c, d = 1 + r * n + i, 1 + r * n + j, 1 + (r + 1) * n + i, 1 + (r + 1) * n + j
        cut = np.linalg.norm(x[a] - x[d], axis=1) < np.linalg.norm(x[b] - x[c], axis=1)
        t += [np.where(cut[:, None], np.stack([a, c, d], 1), np.stack([a, c, b], 1)),
              np.where(cut[:, None], np.stack([a, d, b], 1), np.stack([b, c, d], 1))]
    t.append(np.stack([1 + (k - 1) * n + i, 0 * i + len(x) - 1, 1 + (k - 1) * n + j], 1))
    t = np.concatenate(t)
    return over_head(H, x, t, 1 + (k - 2) * n), right_way(x, t)


def over_head(H, x, t, last):
    """The points before `last` moved outwards until no triangle between them cuts into the head."""
    x, some = x.copy(), t[(t < last + (t.max() - last) // 3).all(1) & (t < last).any(1)]
    by = np.array([(a, b, 6 - a - b) for a in range(7) for b in range(7 - a)]) / 6
    for _ in range(6):
        d = np.einsum("sk,tkj->tsj", by, x[some]) - H.middle
        r = np.linalg.norm(d, axis=-1)
        free = H.from_ear(d + H.middle) > .12 * H.u
        need = np.where(free, H.reach(np.degrees(np.arctan2(d[..., 0], d[..., 2])),
                                      np.degrees(np.arccos(np.clip(-d[..., 1] / r, -1, 1)))) + .01 * H.u - r, 0).max(1)
        push = np.zeros(len(x))
        for i in range(3):
            np.maximum.at(push, some[:, i], need)
        push[last:] = 0
        if push.max() < .003 * H.u:
            break
        d = x - H.middle
        x += d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9) * push[:, None]
    return x


def ball(middle, half, n=12, m=7):
    """A knot of hair."""
    i, j = np.arange(n), (np.arange(n) + 1) % n
    e = np.pi * np.arange(1, m) / m
    a = 2 * np.pi * i / n
    x = np.concatenate([[[0, -1, 0]], np.stack([np.sin(a)[None] * np.sin(e)[:, None], np.repeat(-np.cos(e)[:, None], n, 1),
                                                np.cos(a)[None] * np.sin(e)[:, None]], -1).reshape(-1, 3), [[0, 1, 0]]])
    t = [np.stack([0 * i, 1 + i, 1 + j], 1)]
    for r in range(m - 2):
        a, b, c, d = 1 + r * n + i, 1 + r * n + j, 1 + (r + 1) * n + i, 1 + (r + 1) * n + j
        t += [np.stack([a, c, d], 1), np.stack([a, d, b], 1)]
    t.append(np.stack([1 + (m - 2) * n + i, 0 * i + len(x) - 1, 1 + (m - 2) * n + j], 1))
    x = middle + x * half
    return x, right_way(x, np.concatenate(t))


class Worn:
    """A cap or a hat: the corners of its outline from the front or behind are marks, its edges in the side view tell
    how far ahead the front of it lies in every row, and how far back its back. Beside the head the front runs
    backwards to the outline: by how much, the colours tell, which must be the same in the view from the side."""
    def __init__(self, M):
        self.M, u = M, M.u
        f, s, b = (M.views.get(k) for k in ("front", "side", "back"))
        W, R = int(3 * u), min(v.on.shape[0] * v.k for v in M.views.values())
        self.W = W
        y, x = np.mgrid[:int(R), :2 * W] + .5
        x = x - W
        cloth = lambda v: v.at(soft((v.what == CLOTH).astype(float), .7), x, y)
        ground = f.at(f.on, x, y) < .5
        head = opened(~ground & (cloth(f) < .5), .08 * u)
        head = joined(head, head & (np.abs(x) < .3 * u))
        shape = cloth(b) if b else np.maximum(cloth(f), without_holes((cloth(f) > .5) | head & (y < M.q["iris"])) * 1.)
        same = (shape > .5) & (shape[:, ::-1] > .5)
        if same.sum() > .85 * (shape > .5).sum():
            shape = (shape + shape[:, ::-1]) / 2
        m = opened(shape > .5, .06 * u)
        m = drop(m, .3 * m.sum())
        self.mask = m
        # The marks: the outline's corners
        loops = [l for l, _ in borders(np.where(m, 0, -1))]
        ring = max(loops, key=len)[:-1].astype(float)
        far = int(np.hypot(*(ring - ring.mean(0)).T).argmax())
        ring = np.roll(ring, -far, 0)
        ring = np.stack([even(ring[:, i], 1) for i in (0, 1)], 1)
        keep = simple(np.concatenate([ring, ring[:1]]), .035 * u)[:-1]
        self.corners = ring[keep][:, ::-1] - (W, 0)
        # Its edges in the side view, row by row
        on = s.at(soft((s.what == CLOTH).astype(float), .7), x, y) > .5
        on = drop(opened(on, .04 * u), .2 * on.sum())
        rows = np.nonzero(on.any(1))[0]
        lo, hi = np.array([(np.nonzero(on[r])[0][0], np.nonzero(on[r])[0][-1] + 1) for r in rows]).T - W
        self.edges = []
        for v in (lo, hi):
            k = simple(np.stack([rows, v], 1).astype(float), .045 * u)
            self.edges.append((rows[k] + .5, v[k].astype(float)))
        folds = sorted({round(float(r), 1) for y, _ in self.edges for r in y[1:-1]})
        folds = [f for i, f in enumerate(folds) if not i or f - folds[i - 1] > .12 * u]
        q = []
        for p, e in zip(ring[keep], np.roll(ring[keep], -1, 0)):
            for f in sorted(folds, key=lambda f: (f - p[0]) * np.sign(e[0] - p[0])):     # a corner where a fold meets it
                if min(p[0], e[0]) + .06 * u < f < max(p[0], e[0]) - .06 * u:
                    g = p + (e - p) * (f - p[0]) / (e[0] - p[0])
                    q += self.cuts(p, g)
                    p = g
            q += self.cuts(p, e)
        rim = len(q)
        # How far a place beside the head is on its way from the head to the outline
        c = np.arange(2 * W)
        side = lambda g: np.minimum(c - np.maximum.accumulate(np.where(g, c, -9e3), 1),
                                    np.minimum.accumulate(np.where(g, c, 9e3)[:, ::-1], 1)[:, ::-1] - c)
        inn, out = away(~head, 3 * u), side(ground)
        t = np.where(ground, 1, inn / np.maximum(inn + out, 1e-6))
        self.t, self.under = soft(t, 1), np.minimum(.6 * away(head, .3 * u), .12 * u)     # under the hair it draws back
        step = .3 * u
        gy, gx = np.mgrid[0:R:step * .87, -W:W:step]
        gx = gx + (np.arange(len(gx)) % 2)[:, None] * step / 2
        inner = np.stack([gy.ravel(), gx.ravel() + W], 1)
        self.flare = min((0., .33, .67, 1.), key=self.unlike)
        lines = [np.stack([0 * gx[0] + f, gx[0] + W], 1) for f in folds]
        # and where the front leaves the head
        brim = max((l for l, _ in borders(np.where(head, 0, -1))), key=len).astype(float)
        brim = np.stack([even(brim[:-1, i], 2) for i in (0, 1)], 1)
        lines.insert(0, brim[::max(1, int(.2 * u))])
        deep, reach = away(m, .3 * u), .16
        for more in (inner, *lines[::-1]):          # lines go before the points beside them
            more = more[bilinear(deep, more[:, 0] - .5, more[:, 1] - .5) > reach * u]
            if reach == .06 and len(more):
                inner = inner[((inner[:, None] - more[None]) ** 2).sum(-1).min(1) > (.15 * u) ** 2]
                more = np.concatenate([inner, more])
            inner, reach = more, .06
        q = np.concatenate([np.array(q), inner])
        t, _ = filling(q, np.stack([np.arange(rim), (np.arange(rim) + 1) % rim], 1))
        y, x = q[:, 0], q[:, 1] - W
        z1, z0 = self.sheets(x, y, self.flare)
        n = len(q)
        edge = np.arange(rim)
        k = (edge + 1) % rim
        p = np.concatenate([np.stack([x, y, z1], 1), np.stack([x, y, z0], 1)])
        walls = np.concatenate([np.stack([edge, k, n + edge], 1), np.stack([k, n + k, n + edge], 1)])
        front = t
        have = {tuple(e) for f in front.tolist() for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
        if (0, 1) in have:              # the walls run against the front's edges
            walls = walls[:, ::-1]
        t = np.concatenate([front, front[:, ::-1] + n, walls])
        self.x, self.t3 = p, right_way(p, t)

    def cuts(self, a, b):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / (.42 * self.M.u))))
        return [a + (b - a) * i / n for i in range(n)]

    def sheets(self, x, y, flare):
        z0, z1 = (np.interp(y, *e) for e in self.edges)
        t = bilinear(self.t, y - .5, x + self.W - .5)
        front = z1 + flare * (z0 - z1) * t - bilinear(self.under, y - .5, x + self.W - .5)
        return front, np.minimum(z0, front - .05 * self.M.u)

    def unlike(self, flare):
        """How differently the front and the side view show the front of it beside the head."""
        f, s = self.M.views["front"], self.M.views["side"]
        y, x = np.nonzero(self.mask)
        x, y = x + .5 - self.W, y + .5
        z, _ = self.sheets(x, y, flare)
        t = bilinear(self.t, y - .5, x + self.W - .5)
        cloth = lambda v, a: v.at((v.what == CLOTH).astype(float), a, y) > .5
        ok = (t > .15) & (t < .95) & cloth(f, x)
        both = ok & cloth(s, z)
        if both.sum() < 20:
            return 9.
        light = lambda v, a, by=0: feature(v.at(soft(v.pic, .7), a, y + by))
        want, r = light(f, x), .045 * self.M.u          # a line may lie a little beside itself
        d = np.min([np.linalg.norm(want - light(s, z + i * r, j * r), axis=1) for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)
        return float(np.where(both, d, 1.)[ok].mean())


class Paint:
    """The colours of one piece: only its own pixels of every view, carried on over the rest."""
    def __init__(self, M, own, views=("front", "side", "back"), unit=1., sharp=1., edge=1.2):
        """own: view -> the piece's pixels; unit: the colour of its region; sharp: how much more than usual
        the view counts that looks straight at a place; edge: so many pixels at its edge towards the ground are left out."""
        self.M, self.unit, self.sharp, self.pic, self.sure = M, unit, sharp, {}, {}
        for k in views:
            if k not in M.views:
                continue
            v = M.views[k]
            m = own(v) & (v.on > .7)
            m = away(np.pad(m, ((1, 0), (0, 0))), 3)[1:] > edge / v.k
            m &= ~grown((v.what >= 0) & ~own(v), 1.2 / v.k)
            if m.sum() < 12:
                continue
            self.pic[k], self.sure[k] = filled(linear(v.pic), m, .8 * M.u), soft(m.astype(float), 1)

    def look(self, p, n, exact=4.):
        total, weight = 0, 1e-30
        for k, pic in self.pic.items():
            v = self.M.views[k]
            across, face = {"front": (p[:, 0], n[:, 2]), "back": (p[:, 0], -n[:, 2]), "side": (p[:, 2], np.abs(n[:, 0]))}[k]
            w = (np.maximum(face, 0) + .02) ** (exact * self.sharp) * (.004 + v.at(self.sure[k], across, p[:, 1]))
            total, weight = total + w[:, None] * v.at(pic, across, p[:, 1]), weight + w
        return total / np.reshape(weight, (-1, 1)) / self.unit


class Marked:
    """All of a hair laid through its marks, as hair_trace.Smooth gives it: `parts`, `colour`, `band` (the colour of
    what is worn), objects()."""
    def __init__(self, q):
        self.M = M = Marks(q)
        self.H, self.free = None, []
        hair = lambda v: v.what == HAIR
        self.parts, tints = [skin_of(M)], [(hair, ("front", "side", "back"))]
        if M.bun is not None:
            c, r = M.bun
            near = lambda v: (v.what == HAIR) & (((v.x - c[2 if v.name == "side" else 0]) / r[2 if v.name == "side" else 0]) ** 2
                                                 + ((v.y - c[1]) / r[1]) ** 2 < 1.1)
            self.parts.append(ball(c, r))
            tints.append((near, ("side", "back")))
        worn = all((v.what == CLOTH).any() for v in M.views.values())
        self.colour, self.band = self.usual(hair, 96.5), None
        units = [self.colour] * len(tints)
        if worn:
            M.worn = Worn(M)
            cloth = lambda v: v.what == CLOTH
            self.parts.append((M.worn.x, M.worn.t3))
            tints.append((cloth, ("front", "side", "back")))
            units.append(self.usual(cloth, 97))
            self.band = {"body": None, "colour": screen(units[-1])}
        self.fixed = self.parts
        self.tints = [Paint(M, own, views, unit, *((2.4, .6) if worn and i == len(tints) - 1 else ()))
                      for i, ((own, views), unit) in enumerate(zip(tints, units))]

    def usual(self, own, share):
        c = np.concatenate([linear(v.pic[own(v) & (v.on > .9)]) for v in self.M.views.values()])
        y = c @ (.2126, .7152, .0722)
        g = np.percentile(y, share)
        return np.maximum(np.median(c[np.abs(y - g) <= .06 * g + 1e-6], 0), .004)

    def objects(self):
        x, t = self.whole()
        who = np.repeat(np.arange(len(self.parts)), [len(t) for _, t in self.parts])
        image, uv = painting(self.tints[0], x, t, [(tint, who == i) for i, tint in enumerate(self.tints) if i])
        last = len(self.parts) - 1 if self.band else -1
        return [(x, t, ["hair_band" if w == last else "hair" for w in who], (screen(image), uv))]

    def overlap(self):
        """How well the pieces cover what the pictures show, for every view: what both have, as a share of what
        either has."""
        x, t = self.whole()
        out, p = {}, self.M.q["body"]
        for k, v in self.M.views.items():
            column, ahead = (2, np.abs) if k == "side" else (0, lambda z: z if k == "front" else -z)
            at = lambda q: ((q[:, column] * v.sign + v.zero) / v.k, q[:, 1] / v.k)
            depth = lambda q, f: nearest_surface(*at(q), q[:, 0] if k == "side" else ahead(q[:, 2]), f, v.on.shape)
            seen = depth(x, t) > depth(p, self.M.q["tris"])
            m = (v.what == HAIR) | (v.what == CLOTH)
            out[k] = round(float((seen & m).sum() / max((seen | m).sum(), 1)), 3)
        return out

    def whole(self):
        first = np.cumsum([0] + [len(x) for x, _ in self.parts])
        return np.concatenate([x for x, _ in self.parts]), np.concatenate([t + k for (_, t), k in zip(self.parts, first)])
