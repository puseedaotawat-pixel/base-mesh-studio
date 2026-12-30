"""Pointed locks at the outline of flat hair: where a view shows hair beyond the model, a lock with four sides
grows out of the cap to the tip that the picture has there.
"""
import numpy as np

from hair_fit import at_edge, drawn, outline, outward, sharp
from hair_loft import rings_body
from hair_pixels import away, bilinear, grown, joined, labels, nearest_surface, simple
from sheet import blur, closed, opened

LEAST = .09             # how far a tip stands out at least, in units
SMALL = .3              # one that stands out less is drawn out of the cap, it is no lock of its own
AREA = .018             # and the smallest spot of hair that becomes a lock, in units squared
NEAR = np.array([(1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                 (.5, .5, 0), (0, .5, .5), (.5, 0, .5)])


def thin(x, t, share=.04):
    """Whether a lock is a mere needle: hardly thicker anywhere than a few hundredths of its length."""
    p, long = x[t] - x.mean(0), np.linalg.norm(x[:, None] - x, axis=2).max()
    volume = abs(np.einsum("ij,ij->", p[:, 0], np.cross(p[:, 1], p[:, 2]))) / 6
    return volume < share ** 2 * long ** 3


class Spikes:
    """`parts`: the locks, and `cap`, the first of the parts of the model so far, with some of its points `ends` drawn
    out to the picture's tips: locks grow out of the cap, not out of what hangs."""
    def __init__(self, H, parts, ends, locks=(), sight=None, points=()):
        """locks: those at the outline, see hair_horns.Bare; sight: a hair_shape.Sight of the cap; points: the tips of
        the cap's own locks that the side view shows."""
        self.H, self.V, self.u, u, self.parts, self.sight = H, H.V, H.u, H.u, [], sight
        self.model = {k: self.shown(k, parts)[1] for k in H.V.mask}
        for s in locks:
            self.parts.append(self.wedge(s["k"], {**s, **self.model[s["k"]]}, s["twin"] and {**s["twin"], **self.model["side"]}, points))
        self.tops = np.array([s["tip"] for s in locks]).reshape(-1, 2)
        parts = parts + self.parts
        found = {k: self.tips(k, parts) for k in H.V.mask}
        long = [s for k in ("front", "back") for s in found.get(k, []) if s["far"] >= SMALL * u]
        self.points = sharp(H.V.mask["side"], u) - (H.V.W, 0)
        found["side"] = [s for s in found["side"] if not any(self.same(s, q) for q in long)]
        self.cap = self.pulled(parts, found, ends)
        V, parts, (p, t) = H.V, [self.cap] + parts[1:], self.cap
        skin = np.einsum("bc,fcd->bfd", NEAR, p[t]).reshape(-1, 3)
        self.near = {k: nearest_surface(p[:, 0] + V.W, p[:, 1], p[:, 2] * s, t, (V.R, 2 * V.W))
                     for k, s in (("front", 1), ("back", -1))}
        found = {k: self.tips(k, parts) for k in V.mask}
        used, done = [], []
        for k in ("front", "back", "side"):
            for s in found.get(k, []):
                twin = None
                if k == "side":
                    if s["far"] < SMALL * u or any(s is q for q in used):
                        continue
                    s["x"] = self.beside(s)
                    if s["x"] is None:
                        continue
                else:
                    if any(abs(s["tip"][0] - x) < .16 * u and abs(s["tip"][1] - y) < .1 * u for x, y in done):
                        continue
                    near = [d for d in found["side"] if self.same(d, s) and not any(d is q for q in used)]
                    twin = min(near, key=lambda d: abs(d["tip"][1] - s["tip"][1]), default=self.deep(s, skin))
                    used += [twin] * bool(near)
                x, t = self.make(k, s, twin)
                foot = x[1:5]
                if np.linalg.norm(skin - foot.mean(0), axis=1).min() > .22 * u:
                    continue
                if (np.linalg.norm(foot[0] - foot[2]) < .3 * np.linalg.norm(s["a"][0] - s["b"][0])
                        or np.linalg.norm(foot - foot.mean(0), axis=1).max() < .06 * u or thin(x, t)):       # nothing but a needle
                    continue
                self.parts.append((x, t))
                if k != "side":
                    done.append(s["tip"])

    def deep(self, s, skin):
        """The point of a lock in the side view where the model has hair there already: one in the same row, about as
        far from the cap in space as the tip is in its own view."""
        off = np.abs(self.points[:, 1] - s["tip"][1])
        for i in np.argsort(off):
            if off[i] > .07 * self.u:
                break
            if np.linalg.norm(skin - (*s["tip"], self.points[i, 0]), axis=1).min() < 1.5 * s["far"] + .08 * self.u:
                return {"tip": self.points[i]}
        return None

    def beside(self, s):
        """Where across a lock of the side view lies: in the middle, or where the front or back view has hair in
        its rows; None if nowhere."""
        V, u = self.V, self.u
        k, sign = ("front", 1) if s["tip"][0] > V.q["ear_z"] else ("back", -1)
        if k not in V.mask:
            return 0.
        y, z = np.concatenate([s["a"][:, 1], s["b"][:, 1]]), (s["a"][0, 0] + s["b"][0, 0]) / 2 * sign
        a, b = max(int(y.min()), 0), int(y.max()) + 1
        cap = self.near[k][max(a - int(.25 * u), 0):b].max(0) > z - .25 * u
        x = np.nonzero((V.mask[k][a:b].mean(0) > .6) & cap)[0] + .5 - V.W
        if not len(x):
            return None
        x = x[np.abs(x).argmin()]
        return 0. if abs(x) < .06 * u else float(x + np.sign(x) * .06 * u)

    def same(self, a, b):
        """Whether two tips of different views may be one lock: they lie in one row and stand out about as far."""
        return abs(a["tip"][1] - b["tip"][1]) < .07 * self.u and abs(a["far"] - b["far"]) < .35 * self.u

    def pulled(self, parts, found, ends, reach=.35):
        """The cap with the end of a layer drawn out to each tip that stands out only a little: no lock of its own
        there. The side view moves no point to another row that makes the outline in the front or the back view.
        reach: how far a point may go, in units."""
        (x, t), u, V = parts[0], self.u, self.V
        n, a = outward(x, t)
        held, own = np.any([at_edge(V, k, x, *drawn(V, parts, k))[1] for k in V.mask if k != "side"], 0), np.full(len(x), "")
        if self.sight:                  # a point stays where the view has it that sees it best
            m = len(self.sight.best)
            own = np.concatenate([np.where(self.sight.sure, np.array(self.sight.names)[self.sight.best], ""), own[m:]])
        for k, tips in found.items():
            axis = [2 if k == "side" else 0, 1]
            for s in tips:
                if k != "side" and len(self.tops) and np.linalg.norm(self.tops - s["tip"], axis=1).min() < .2 * u:
                    continue            # that is what is left beside a lock
                far = np.linalg.norm(x[ends][:, axis] - s["tip"], axis=1)
                for j in np.argsort(far)[:6] if s["far"] < SMALL * u else ():
                    i, y = ends[j], x.copy()
                    stays = k == "side" and held[i] or own[i] not in ("", k)
                    if stays and abs(x[i, 1] - s["tip"][1]) > .07 * u or own[i] == k:
                        continue
                    y[i, axis] = s["tip"][0], x[i, 1] if stays else s["tip"][1]
                    near = (t == i).any(1) & (a > 1e-5 * u * u)
                    if far[j] < reach * u and ((n[near] * outward(y, t[near])[0]).sum(1) > .3).all():
                        x = y
                        break
        return x, t

    @staticmethod
    def place(k, a, y, d):
        """A point of a view in space: a across, y the row, d how near."""
        return (d, y, a) if k == "side" else (a, y, -d if k == "back" else d)

    # ---------------------------------------------------------------- what stands out

    def shown(self, k, parts):
        """Where a view sees anything, the cap (the first of the parts) and hair; and how deep the cap lies there: its
        middle, its front and its rear."""
        V, F, B = self.V, [], []
        for p, t in parts + [(V.body, V.bald)]:
            a, d = (p[:, 2], p[:, 0]) if k == "side" else (p[:, 0], -p[:, 2] if k == "back" else p[:, 2])
            F.append(nearest_surface(a + V.W, p[:, 1], d, t, (V.R, 2 * V.W)))
            B.append(nearest_surface(a + V.W, p[:, 1], -d, t, (V.R, 2 * V.W)))
        F, B = np.stack(F), np.stack(B)
        on, own, hair = np.isfinite(F).any(0), np.isfinite(F[0]), np.isfinite(F[:-1]).any(0)
        who = np.where(hair, F[:-1].argmax(0), len(F) - 1)[None]
        front, rear = (np.where(on, np.take_along_axis(q, who, 0)[0], 0) for q in (F, B))
        return (on, own, hair), {"mid": (front - rear) / 2, "own": own, "front": np.where(own, F[0], 0),
                                 "rear": np.where(own, -B[0], 0)}

    def tips(self, k, parts):
        """Where hair shows beyond the model, cut into pieces with one tip each: its two edges `a` and `b` from
        the model to the `tip`, how `far` that stands out, and the model's middle, front and rear depths there."""
        V, P, u, W, shape = self.V, self.H.P, self.u, self.V.W, (self.V.R, 2 * self.V.W)
        (on, own, hair), model = self.shown(k, parts)
        m, cover, free = V.mask[k], closed(on, .03 * u), ~np.isfinite(V.depth[k])
        m = m | closed(m, .05 * u) & ~V.skinny[k] & V.on[k]
        rest = opened(m & ~cover, .028 * u) & free
        rest = joined(m & ~cover & free & (away(~rest, .1 * u) < .07 * u), rest)
        nape = P.root is not None and P.root > V.chin - .6 * u
        hung = away(~P.tail[k], .3 * u) < .28 * u if k == "side" and P.tail[k].any() and not nape else np.zeros(shape, bool)
        far, by_cap, by_hair = away(~cover, 1.6 * u), away(~own, 5) < 3.5, away(~hair, 5) < 3.5
        lab, out = labels(rest), []
        n = np.bincount(lab.ravel())
        n[0] = 0
        for i in np.nonzero(n > AREA * u * u)[0]:
            s = lab == i
            a, b = (s & by_cap).sum(), (s & by_hair).sum()
            if a < .15 * u or a < .5 * b or (s & hung).sum() > .5 * n[i] or far[s].max() < LEAST * u:
                continue
            line = self.free_edge(s, cover)
            if line is not None:
                out += [{**e, **model} for e in self.cut(line, bilinear(far, line[:, 1] - .5, line[:, 0] + W - .5))]
        return out

    def free_edge(self, s, cover):
        """The outline of a spot from where it leaves the model to where it comes back."""
        line, q = max(outline(s), key=len), grown(cover, 1.6)
        at = lambda p: q[np.clip(p[:, 1].astype(int), 0, q.shape[0] - 1), np.clip(p[:, 0].astype(int), 0, q.shape[1] - 1)]
        on, n = at(line - .5) | at(line + (-.5, .0)) | at(line), len(line)
        if on.all() or not on.any():
            return None
        # The longest stretch away from the model
        best, start = (0, 0), None
        for i, touches in enumerate(np.concatenate([on, on])):
            if touches:
                start = None
                continue
            start = i if start is None else start
            if i - start + 1 > best[0] and i - start < n:
                best = i - start + 1, start
        p = line[np.arange(best[1] - 1, best[1] + best[0] + 1) % n] - (self.V.W, 0)
        if len(p) < 9:
            return None
        return np.stack([blur(p[:, j:j + 1], max(.012 * self.u, .5), 0)[:, 0] for j in (0, 1)], 1)

    def cut(self, line, far):
        """The tips of a stretch of outline: where it is farther from the model than on both sides."""
        u, keep, good, out = self.u, np.array(simple(line, .03 * self.u)), [], []
        v = far[keep]
        for i in range(1, len(keep) - 1):
            if v[i] >= v[i - 1] and v[i] >= v[i + 1] and v[i] > LEAST * u:
                if good and v[good[-1]:i + 1].min() > min(v[good[-1]], v[i]) - .07 * u:        # not a tip by itself
                    good[-1] = max(good[-1], i, key=lambda j: v[j])
                else:
                    good.append(i)
        for j, i in enumerate(good):
            a = keep[good[j - 1] + int(v[good[j - 1]:i + 1].argmin())] if j else 0
            b = keep[i + int(v[i:good[j + 1] + 1].argmin())] if j + 1 < len(good) else len(line) - 1
            t = keep[i]
            if min(t - a, b - t) >= 2:
                p, q = line[a:t + 1].copy(), line[t:b + 1][::-1].copy()
                p[-1] = q[-1] = tip = self.sharp(p, q)
                out.append({"a": p, "b": q, "tip": tip, "far": far[t]})
        return out

    def sharp(self, a, b):
        """The tip where both edges meet if they run on straight: a picture loses the last bit of a thin point."""
        u, t, P = self.u, a[-1], []
        for l in (a, b):
            r = np.linalg.norm(l - t, axis=1)
            q = l[(r > .05 * u) & (r < .32 * u)]
            if len(q) < 3:
                return t
            P.append((q.mean(0), np.linalg.eigh(np.cov((q - q.mean(0)).T))[1][:, 1]))
        (p, d), (q, e) = P
        cross = d[0] * e[1] - d[1] * e[0]
        if abs(cross) < .15:
            return t
        x = p + d * (((q - p)[0] * e[1] - (q - p)[1] * e[0]) / cross)
        return x if np.linalg.norm(x - t) < .16 * u and (x - t) @ (t - (a[0] + b[0]) / 2) > 0 else t

    # ---------------------------------------------------------------- a lock

    def wedge(self, k, s, twin, points):
        """A lock at the outline from notch to notch: its edges are where the views have them, and it stands on the cap
        with four corners. twin: the same lock in the side view; points: see __init__."""
        V, u, W, tip, sign = self.V, self.u, self.V.W, s["tip"], -1 if k == "back" else 1
        m = 3 if max(bend(e[l]) for e in (s, twin) if e for l in "ab") > .05 * u else 2
        a, b = self.based(s, m)
        low, long = (a[0] + b[0]) / 2, np.linalg.norm(tip - (a[0] + b[0]) / 2)
        first = [self.place(k, *p, self.look(s, "mid", p)) for p in (a[0], b[0])]
        if twin:
            c, d = self.based(twin, m)
            if c[0, 0] < d[0, 0]:
                c, d = d, c
            end = np.array([tip[0], (tip[1] + twin["tip"][1]) / 2, twin["tip"][0]])
            others = [self.place("side", *p, self.look(twin, "mid", p)) for p in (c[0], d[0])]
        else:                           # its ridge runs from the tip ahead, down onto the cap
            sx, side = np.sign(tip[0] - low[0]) or 1, self.model["side"]
            near = [p for p in points if p[0] * sx > 0 and abs(p[1] - tip[1]) < .16 * u]
            z = min(near, key=lambda p: abs(p[1] - tip[1]))[2] if near else (first[0][2] + first[1][2]) / 2 - .35 * u
            end = np.array([*tip, z])
            others = []
            for far, out in ((np.clip(.9 * long, .4 * u, .8 * u), .02), (.1 * u, -.05)):
                p = np.array([z + far, low[1]])
                while far > .05 * u and not self.look(side, "own", p):
                    far *= .8
                    p[0] = z + far
                x = self.look(side, "front" if sx > 0 else "rear", p) if self.look(side, "own", p) else low[0]
                others.append((x + sx * out * u, p[1], p[0]))
        ring = np.array([first[0], others[0], first[1], others[1]], float)
        rings = [ring]
        for j in range(1, m - 1):       # further out the edges bend as the views have them
            t = j / (m - 1)
            r = ring * (1 - t) + end * t
            r[0, :2], r[2, :2] = a[j], b[j]
            if twin:
                r[1, 1:], r[3, 1:] = c[j][::-1], d[j][::-1]
            rings.append(r)
        root = ring.mean(0) + (ring.mean(0) - end) / max(np.linalg.norm(ring.mean(0) - end), 1e-9) * min(.3 * u, .5 * long)
        return rings_body([[root], *rings, [end]])

    def based(self, s, m):
        """Both edges of a lock from its notches to its tip as m points, the first ones a little inside the cap."""
        a, b, own = evenly(s["a"], m), evenly(s["b"], m), s["own"]
        w = (a[0] + b[0]) / 2 - s["tip"]
        w /= max(np.linalg.norm(w), 1e-9)
        for l in (a, b):
            for f in np.arange(0, .5, .02) * self.u:
                if self.look({"own": own}, "own", l[0] + w * f):
                    l[0] = l[0] + w * (f + .04 * self.u)
                    break
        return a, b

    def make(self, k, s, twin):
        """The lock of a tip: points (its root, then rings of four, the tip last) and triangles. twin: the same
        lock in the side view, which then gives its depth."""
        V, u, W, tip, own, sign = self.V, self.u, self.V.W, s["tip"], s["own"], -1 if k == "back" else 1
        axis = (s["a"][0] + s["b"][0]) / 2 - tip
        long = np.linalg.norm(axis)
        if twin is not None and "a" in twin and ("area" in twin or abs(axis[1]) > .6 * long):
            return self.upright(k, s, twin)
        m = 3 if max(bend(s["a"]), bend(s["b"])) > .05 * u else 2
        a, b, q, z = self.rooted(s, m)
        z = s["x"] if k == "side" else z
        wide, t = np.linalg.norm(a - b, axis=1) / 2, np.linspace(0, 1, m)
        thick, end, mid = .8 * wide, z, np.full(m, float(z))
        if twin is not None:
            end = twin["tip"][0] * sign
            mid = z + (end - z) * np.maximum(t, .5)
        elif k != "side" and abs(axis[0]) > .5 * long:      # it points aside: and a little back, as hair does
            back = min(.4 * u, .7 * s["far"])
            line = V.mask["side"][int(np.clip(tip[1], 0, V.R - 1))]
            while back > .05 * u and not line[int(np.clip((z - sign * back) * sign + W, 0, 2 * W - 1))]:
                back *= .7
            end = z - sign * back
            mid = z + sign * .35 * back + (end - z - sign * .35 * back) * t
            thick = thick + .45 * back * (1 - t)
        elif k != "side":                       # it stands up or hangs: where the side view has hair in its row
            end = sign * self.ahead(tip[1], sign * z)
            mid = z + (end - z) * t
        root = q + axis / max(long, 1e-9) * min(.4 * u, .6 * s["far"] + .1 * u)
        rings = [[self.place(k, *root, z if twin is None else (z + mid[0]) / 2)], self.foot(k, a[0], b[0], q, thick[0], s)]
        for j in range(1, m - 1):
            c, e = (a[j] + b[j]) / 2, (a[j] - b[j]) / 2
            rings.append([self.place(k, *(c + e * x), mid[j] + max(thick[j], 1e-3) * y)
                          for x, y in ((1, 0), (0, 1), (-1, 0), (0, -1))])
        return rings_body([*rings, [self.place(k, *a[-1], end)]])

    def rooted(self, s, m):
        """Both edges of a tip as m points, the first ones a little inside the cap; a place of the cap near them, and
        how deep that lies."""
        a, b, own, W, u = evenly(s["a"], m), evenly(s["b"], m), s["own"], self.V.W, self.u
        base = (a[0] + b[0]) / 2
        ys, xs = np.nonzero(own & (away(own, .12 * u) > .07 * u))
        j = ((xs + .5 - W - base[0]) ** 2 + (ys + .5 - base[1]) ** 2).argmin()
        q = np.array([xs[j] + .5 - W, ys[j] + .5])
        d = (q - base) / max(np.linalg.norm(q - base), 1e-9) * .05 * u
        a[0], b[0] = self.inwards(a[0] + d, q, own), self.inwards(b[0] + d, q, own)
        return a, b, q, s["mid"][ys[j], xs[j]]

    def upright(self, k, s, twin):
        """A lock that stands up or hangs, which two views show from the side: every edge is where its own view has it,
        and in the middle between the other view's edges at the same row."""
        u, sign = self.u, -1 if k == "back" else 1
        m = 3 if max(bend(e[l]) for e in (s, twin) for l in "ab") > .05 * u else 2
        (a, b, *_), (c, d, *_) = self.rooted(s, m), self.rooted(twin, m)
        if (c[0, 0] - d[0, 0]) * sign < 0:
            c, d = d, c
        middle = lambda e, y: np.mean([np.interp(y, *l[np.argsort(l[:, 1], kind="stable")][:, ::-1].T)
                                       for l in (e["a"], e["b"])])
        inside = lambda e, p, v: np.clip(v, *np.sort([self.look(e, "rear", p) + .03 * u,
                                                      self.look(e, "front", p) - .03 * u]))
        rings = []
        for j in range(m - 1):
            deep = [middle(twin, p[1]) * sign for p in (a[j], b[j])]
            wide = [middle(s, p[1]) for p in (c[j], d[j])]
            if not j:                       # it starts inside the cap
                deep = [inside(s, p[0], v) for p, v in zip((a, b), deep)]
                wide = [inside(twin, p[0], v) for p, v in zip((c, d), wide)]
            rings.append([self.place(k, *a[j], deep[0]), self.place("side", *c[j], wide[0]),
                          self.place(k, *b[j], deep[1]), self.place("side", *d[j], wide[1])])
        tip = np.array([s["tip"][0], (s["tip"][1] + twin["tip"][1]) / 2, twin["tip"][0]])
        base = np.mean(rings[0], 0)
        root = base + (base - tip) / max(np.linalg.norm(base - tip), 1e-9) * min(.4 * u, .6 * s["far"] + .1 * u)
        return rings_body([[root], *rings, [tip]])

    def look(self, s, what, p):
        """What a view says about the cap at a place."""
        return float(s[what][int(np.clip(p[1], 0, self.V.R - 1)), int(np.clip(p[0] + self.V.W, 0, 2 * self.V.W - 1))])

    def ahead(self, row, z):
        """The place nearest to z where the side view has hair in a row, or z where it has none near."""
        on = np.nonzero(self.V.mask["side"][int(np.clip(row, 0, self.V.R - 1))])[0] + .5 - self.V.W
        near = on[np.abs(on - z).argmin()] if len(on) else z
        return float(near) if abs(near - z) < .8 * self.u else z

    def foot(self, k, a, b, q, thick, s):
        """The four corners a lock grows from, all inside the cap: its two edges, and before and behind its
        middle."""
        at = lambda what, p: self.look(s, what, p)
        c, d = self.inwards((a + b) / 2, q, s["own"]), .03 * self.u
        m = at("mid", c)
        front, rear = max(at("front", c) - d, m), min(at("rear", c) + d, m)
        return [self.place(k, *a, at("mid", a)), self.place(k, *c, min(m + thick, front)),
                self.place(k, *b, at("mid", b)), self.place(k, *c, max(m - thick, rear))]

    def inwards(self, p, q, own):
        """A point moved towards q, which lies inside the cap, until the cap covers it."""
        l = p + (q - p) * np.linspace(0, .9, 19)[:, None]
        on = own[np.clip(l[:, 1].astype(int), 0, own.shape[0] - 1),
                 np.clip((l[:, 0] + self.V.W).astype(int), 0, own.shape[1] - 1)]
        return l[min(int(np.argmax(on)) + 1, 18)] if on.any() else l[-1]


def evenly(line, n):
    """n places evenly along a line of points."""
    l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return np.stack([np.interp(np.linspace(0, l[-1], n), l, v) for v in line.T], 1)


def bend(l):
    """How far a line of points strays from the straight way between its ends."""
    d, v = l[-1] - l[0], l - l[0]
    return np.abs(v[:, 0] * d[1] - v[:, 1] * d[0]).max() / max(np.linalg.norm(d), 1e-9)
