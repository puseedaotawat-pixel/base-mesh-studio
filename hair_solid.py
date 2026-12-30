"""Smooth hair: one rounded solid of little cells, whose surface is thinned out to few triangles.

The solid is what the shell round the head (hair_views.Shell) and the views have in common: hair is where
every view that sees a place shows hair or something before it. What a view shows and the solid lacks is
added as rounded locks. Numbers of the cells are distances in pixels, positive inside the hair.
"""
import numpy as np

from hair_fit import outward
from hair_pixels import away, bilinear, drop, grown, joined, labels, signed, without_holes
from hair_views import ROUND, lay, spans
from mesher import _sheets
from sheet import blur, closed, opened, soft

CELL = .045             # a cell's side, in units
LEAST = .13             # hair is at least this thick on the head
BRIM = .1               # and thinner this near to its edge in a view
EVEN = .045, .03        # bumps this small are taken off, by this much at most
CROWN = .5              # the top of the head: down to here from its highest place
THIN = .09              # a hole in the hair there is closed with a layer this thick


# ------------------------------------------------------------------ a surface of cells

def untangle(v):
    """Fills corners where the inside meets itself across an edge only, so that every edge of the surface has
    two sides."""
    v = v.copy()
    for _ in range(40):
        done = True
        for a, b in ((0, 1), (0, 2), (1, 2)):
            s = lambda i, j: tuple(slice(i, v.shape[k] - 1 + i) if k == a else slice(j, v.shape[k] - 1 + j) if k == b
                                   else slice(None) for k in range(3))
            p, q, r, w = v[s(0, 0)], v[s(1, 1)], v[s(1, 0)], v[s(0, 1)]
            for x, y, m, n, i, j in ((p, q, r, w, (1, 0), (0, 1)), (r, w, p, q, (0, 0), (1, 1))):
                bad = (x > 0) & (y > 0) & (m <= 0) & (n <= 0)
                if bad.any():
                    done, first, f = False, m >= n, np.zeros(v.shape, bool)
                    f[s(*i)] |= bad & first
                    f[s(*j)] |= bad & ~first
                    v[f] = 1e-3
        if done:
            break
    return v


def nets(value, lo, cell, relax=2):
    """Surface nets of a grid of numbers, positive inside: points, and quads counter-clockwise from outside.
    lo: the place of the first number; relax: how often the points are evened out."""
    v, lo = untangle(np.pad(value, 1, constant_values=-1.)), lo - cell
    inside, n = v > 0, np.array(v.shape) - 1
    pattern, sheets = np.zeros(n, int), _sheets()
    for c in range(8):
        x, y, z = c >> 2, c >> 1 & 1, c & 1
        pattern |= inside[x:x + n[0], y:y + n[1], z:z + n[2]].astype(int) << c
    keys, points, out = [], [], []
    for a in range(3):
        b, c, low, high = (a + 1) % 3, (a + 2) % 3, [slice(None)] * 3, [slice(None)] * 3
        low[a], high[a] = slice(None, -1), slice(1, None)
        low, high = tuple(low), tuple(high)
        at = np.argwhere(inside[low] != inside[high])
        f0, f1 = v[low][tuple(at.T)], v[high][tuple(at.T)]
        p = lo + at * cell
        p[:, a] += cell * f0 / (f0 - f1)
        around = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            q = at.copy()
            q[:, b] += du
            q[:, c] += dv
            around.append(np.ravel_multi_index(tuple(q.T), n) * 12 + sheets[pattern[tuple(q.T)], a * 4 - du * 2 - dv])
        keys.append(np.stack(around, 1))
        points.append(p)
        out.append(f0 > 0)
    used, quads = np.unique(np.concatenate(keys), return_inverse=True)
    quads = quads.reshape(-1, 4)
    p = np.zeros((len(used), 3))
    np.add.at(p, quads, np.concatenate(points)[:, None])
    p /= np.bincount(quads.ravel())[:, None]
    quads = np.where(np.concatenate(out)[:, None], quads, quads[:, ::-1])
    ends = np.concatenate([quads[:, [i, (i + 1) % 4]] for i in range(4)])
    count = np.bincount(ends[:, 0], minlength=len(p))[:, None]
    for _ in range(relax):
        near = np.zeros_like(p)
        np.add.at(near, ends[:, 0], p[ends[:, 1]])
        p = settle((p + near / count) / 2, v, lo, cell)
    return p, quads


def look(v, p):
    """The numbers of a grid at points given in cells."""
    p = np.clip(p, 0, np.array(v.shape) - 1.001)
    i = p.astype(int)
    f, o = p - i, 0
    for c in range(8):
        d = np.array([c >> 2, c >> 1 & 1, c & 1])
        o = o + np.where(d, f, 1 - f).prod(1) * v[i[:, 0] + d[0], i[:, 1] + d[1], i[:, 2] + d[2]]
    return o


def settle(p, v, lo, cell, steps=2):
    """Slides points along the slope of the numbers back to where they are 0."""
    q = (p - lo) / cell
    for _ in range(steps):
        g = np.stack([look(v, q + e) - look(v, q - e) for e in np.eye(3) * .5], 1)
        m = look(v, q)[:, None] * g / np.maximum((g * g).sum(1), 1e-6)[:, None]
        q = q - m * np.minimum(1, .4 / np.maximum(np.linalg.norm(m, axis=1)[:, None], 1e-9))
    return q * cell + lo


def ridge(d):
    """For every pixel of a mask, given how deep inside it lies: the radius of the largest disc in the mask
    that covers it."""
    h, w = d.shape
    p = np.pad(d, 1)
    near = np.stack([p[1 + a:h + 1 + a, 1 + b:w + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b])
    ys, xs = np.nonzero((d > .5) & (d + .7 > near.max(0)) & (d >= near.min(0) + .3))
    out, order = d.copy(), np.argsort(d[ys, xs])
    for y, x in zip(ys[order], xs[order]):
        r = d[y, x]
        k = int(r) + 1
        a, b, c, e = max(y - k, 0), min(y + k + 1, h), max(x - k, 0), min(x + k + 1, w)
        gy, gx = np.ogrid[a - y:b - y, c - x:e - x]
        np.maximum(out[a:b, c:e], np.where(gy * gy + gx * gx <= r * r, r, 0), out=out[a:b, c:e])
    return out


def blend(a, b, k):
    """The larger of two, rounded where they meet."""
    h = np.maximum(k - np.abs(a - b), 0)
    return np.maximum(a, b) + h * h / (4 * k)


# ------------------------------------------------------------------ the solid

def curls(V, S, reach):
    """A thin curled lock above the crown, if there is one: its middle line in space (`line`) with half its
    widths (`half`), and the pixels it takes in the views (`pixels`). reach: how far below a point the root of a
    lock has to go."""
    u, row, got = V.u, np.arange(V.R)[:, None], {}
    for k in V.mask:
        lab = labels(V.mask[k] & (row < S.top - .06 * u))
        n = np.bincount(lab.ravel())
        n[0] = 0
        for i in np.nonzero(n > .02 * u * u)[0]:
            s = lab == i
            now, line = s & (row >= S.top - .06 * u - 1.5), []
            if not now.any():
                continue
            # Rings of pixels, step by step from the root: their middles are the line
            left = s & ~now
            while now.any():
                y, x = np.nonzero(now)
                line.append((x.mean() + .5 - V.W, y.mean() + .5, len(x)))
                g = now.copy()
                g[1:] |= now[:-1]
                g[:-1] |= now[1:]
                g[:, 1:] |= now[:, :-1]
                g[:, :-1] |= now[:, 1:]
                now = g & left
                left &= ~now
            p = np.array(line)
            for c in (0, 1):
                p[:, c] = blur(p[:, c:c + 1], 2., 0)[:, 0]
            along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))])
            wide = n[i] / max(along[-1], 1)
            if along[-1] > 2.6 * wide and wide < .34 * u and (k not in got or along[-1] > got[k][1][-1]):
                got[k] = p, along, s, wide
    if "front" not in got:
        return []
    q = np.linspace(0, 1, 13)
    at = lambda k, c: np.interp(q * got[k][1][-1], got[k][1], got[k][0][:, c])
    x, y, z = at("front", 0), at("front", 1), np.full(13, np.interp(S.top, S.rows, S.zm))
    if "side" in got:
        y, z = (y + at("side", 1)) / 2, at("side", 0)
    p, along, _, wide = got["front"]
    half = np.interp(q * along[-1], along, blur(p[:, 2:] / 2, 2., 0)[:, 0])
    half = np.minimum(half, wide * .75) * np.interp(q, [0, .55, 1], [1, 1, .05])
    line = np.stack([x, y, z], 1)
    return [{"line": np.concatenate([[line[0] + (0, reach(line[0]), 0)], line]), "half": np.concatenate([half[:1], half]),
             "pixels": {k: closed(g[2], .05 * u) for k, g in got.items()}}]


class Solid:
    """`value`: a number for every cell. S: the shell; gone: pixels of the views that something else makes
    (a tail, locks that hang down); curls: likewise, thin locks above the crown."""
    def __init__(self, S, gone, curls):
        self.S, self.P, self.V, self.gone, self.curls = S, S.P, S.V, gone, curls
        V, u = S.V, S.V.u
        self.u, self.cell = u, CELL * u
        self.grid()
        self.body()
        self.value = self.shell()
        self.value = np.maximum(self.value, self.on_skin()).astype(np.float32)
        for k in ("front", "side", "back"):
            if k in V.mask:
                self.add_rest(k)
        self.value = self.whole(self.even(self.shorn(self.value)))

    def grid(self):
        """The places of the cells: X across, Y the rows, Z ahead; the same as pictures gx, gy, gz to reckon with."""
        V, c = self.V, self.cell
        z = np.nonzero(V.mask["side"])[1]
        x1 = max(np.abs(np.nonzero(V.mask[k])[1] + .5 - V.W).max() for k in V.mask if k != "side") + 3 * c
        low = max(np.nonzero(m)[0].max() for m in V.mask.values())
        top = min(np.nonzero(m)[0].min() for m in V.mask.values())
        self.X = np.arange(-np.ceil(x1 / c), np.ceil(x1 / c) + 1) * c
        self.Y = np.arange(top - 3 * c, low + 3 * c, c)
        self.Z = np.arange(z.min() - V.W - 3 * c, z.max() - V.W + 4 * c, c)
        self.lo = np.array([self.X[0], self.Y[0], self.Z[0]])
        self.gx, self.gy, self.gz = self.X[:, None, None], self.Y[None, :, None], self.Z[None, None, :]
        self.size = len(self.X), len(self.Y), len(self.Z)

    def at(self, k, a):
        """A picture of a view on the grid: x by row (front, back) or row by z (side)."""
        if k == "side":
            return bilinear(a, self.Y[:, None] - .5, self.Z[None] + self.V.W - .5)
        return bilinear(a, self.Y[None] - .5, self.X[:, None] + self.V.W - .5)

    def through(self, k, a):
        """A picture of a view as it goes through the whole grid, along the line of sight."""
        a = self.at(k, a)
        return a[None] if k == "side" else a[:, :, None]

    def towards(self, k):
        """How near the cells are to the eye of a view."""
        return np.abs(self.gx) if k == "side" else self.gz if k == "front" else -self.gz

    def dense(self, d):
        """A picture of depths without gaps: beyond the edge it goes on with the nearest number."""
        d = d.copy()
        for axis in (1, 0):
            for way in (1, -1):
                q = np.moveaxis(d, axis, 1)[:, ::way]
                last = np.maximum.accumulate(np.where(np.isfinite(q), np.arange(q.shape[1]), 0), 1)
                q[:] = np.where(np.isfinite(q), q, np.take_along_axis(q, last, 1))
        return np.where(np.isfinite(d), d, -9e3)

    def body(self):
        """`inside`: how deep the cells lie in the bald head."""
        u, skull = self.u, self.V.skulls
        f, b, s = (self.at(k, self.dense(skull[v])) for k, v in (("front", "front"), ("front", "back"), ("side", "side")))
        front, side = (self.at(k, signed(without_holes(np.isfinite(skull[k])), .5 * u)) for k in ("front", "side"))
        deep = np.minimum(np.minimum(f[:, :, None] - self.gz, b[:, :, None] + self.gz), s[None] - np.abs(self.gx))
        deep = np.minimum(deep, np.minimum(front[:, :, None], side[None]))
        self.inside = np.broadcast_to(deep, self.size).astype(np.float32)

    def deep(self, p):
        """How deep points lie in the bald head (negative: how far outside)."""
        return look(self.inside, (p - self.lo) / self.cell)

    def allowed(self, k):
        """Where hair may be seen: hair, what is worn on it, and the thin lines and gaps between the two."""
        V, u = self.V, self.u
        m = V.mask[k] | V.worn[k]
        m = closed(m, .04 * u) | closed(m, .15 * u) & V.on[k] & ~V.skinny[k]
        return (soft(m.astype(float), .04 * u) > .5) | V.mask[k] & (np.arange(V.R)[:, None] < self.S.top + .1 * u)

    def shell(self):
        """The shell round the head, cut where a view shows no hair, and where none shows that there is any."""
        S, V, u, gx, gy, gz = self.S, self.V, self.u, self.gx, self.gy, self.gz
        row, reach = np.arange(V.R)[:, None], 1.3 * u
        xc, hx, zm, hf, hb, _ = (s[None, :, None] for s in S.section(np.interp(self.Y, S.rows, np.arange(len(S.rows)))))
        hx, hf, hb = (np.maximum(h, .02 * u) for h in (hx, hf, hb))
        rho = (np.abs((gx - xc) / hx) ** ROUND + np.abs((gz - zm) / np.where(gz > zm, hf, hb)) ** ROUND) ** (1 / ROUND)
        slope = np.sqrt(sum(d * d for d in np.gradient(rho, self.cell)))
        shell = np.clip((1 - rho) / np.maximum(slope, .15 / u), -u, u)
        shell = np.minimum(np.minimum(shell, gy - S.top), S.low - gy).astype(np.float32)
        self.agree, self.word, self.hair, proof = 9e9, {}, {}, -9e9
        for k in V.mask:
            m, d, bare = self.allowed(k), V.depth[k], V.skulls[k]
            seen, tail = np.isfinite(d), self.P.tail[k]
            ear = drop(seen & ~(np.isfinite(bare) & (d < bare + .03 * u)), (.05 * u) ** 2) & (row < V.chin + .1 * u)
            own = m & ~tail | V.worn[k] & np.isfinite(bare) & (row < V.iris)
            near = np.clip(2 - away(~own, .3 * u) / (.1 * u), 0, 1) * (row < V.chin + .1 * u)
            # A view says yes where it shows hair, and where the body or something else stands before the place
            edge = np.maximum(signed(V.on[k] & ~tail, .5 * u), signed(seen, .5 * u) + .08 * u * near)
            behind = self.through(k, self.dense(d)) - self.towards(k)
            behind = behind - self.through(k, .05 * u + .05 * u * soft(ear.astype(float), .03 * u))
            hidden = np.minimum(self.through(k, edge), behind)
            word = np.maximum(self.through(k, signed(m, reach)), hidden).astype(np.float32)
            if k == "side":
                word = np.maximum(word, self.over_face(reach))
                word = np.minimum(word, self.beside_ear()).astype(np.float32)
            self.word[k], self.agree = word, np.minimum(self.agree, word)
            # What shows it: hair at that place of the view, and not the head, the neck or the body before it
            self.hair[k] = self.through(k, signed(own | ear & (away(~own, .5 * u) < .45 * u), reach))
            clear = np.maximum(self.towards(k) - self.through(k, self.dense(bare)),
                               -self.through(k, signed(np.isfinite(bare), .5 * u)))
            proof = np.maximum(proof, np.minimum(self.hair[k], clear + .05 * u))
        self.proof = proof.astype(np.float32)
        self.keep = np.minimum(np.minimum(self.agree, .01 * u - self.inside), self.proof + .03 * u)
        nape = (gy < min(S.low, V.chin + .5 * u)) & (gz < V.q["ear_z"] - .15 * u) & (np.abs(gx) < .5 * u)
        least = np.where((gy < V.chin) | nape, self.inside + LEAST * u, -9e9)
        return np.minimum(np.maximum(shell, np.clip(least, -u, u)), self.keep).astype(np.float32)

    def beside_ear(self, thick=.2):
        """Where the side view shows the ear, the locks before it lie on the cheek: what the front view has farther
        out there is the hair behind the ear."""
        V, u = self.V, self.u
        ear = V.ear_of("side")
        if ear.sum() < (.15 * u) ** 2 or (V.mask["side"] | V.worn["side"])[ear].mean() > .5:
            return 9e9
        far = np.interp(self.Y, [V.q["ear"]["top"][1] - .3 * u, V.q["ear"]["top"][1] + .05 * u], [3 * u, thick * u])
        return np.maximum(self.inside + far[None, :, None], V.q["ear_z"] - .3 * u - self.gz)

    def over_face(self, reach):
        """Before the ears the front view says which skin of the head is under hair; the side view may put a
        lock's edge a little elsewhere."""
        V, u = self.V, self.u
        d, y, z = V.skulls["side"], np.arange(V.R)[:, None], np.arange(2 * V.W)[None] + .5 - V.W
        ok = np.isfinite(d)
        x = np.where(ok, d, 0)
        head = signed(without_holes(np.isfinite(V.skulls["front"])), .5 * u) - .12 * u
        f = np.minimum(signed(self.allowed("front"), reach), head)
        ok &= (y < V.chin) & (z > V.q["ear_z"] - .05 * u)
        left, right = (np.minimum(self.at("side", np.where(ok, bilinear(f, y + 0. * z, s * x + V.W - .5), -reach)),
                                  self.at("side", signed(ok, .5 * u))) for s in (-1, 1))
        over = np.minimum(np.where(self.gx > 0, right[None], left[None]), self.inside + .35 * u)
        return np.minimum(over, self.through("side", signed(self.allowed("side"), reach)) + .15 * u)

    def on_skin(self):
        """No gap between the head and the hair over it: where the view that looks at a spot of the skin shows
        hair, everything up to that hair is hair, and at least a thin layer."""
        V, u, v = self.V, self.u, self.value
        slope = [-d for d in np.gradient(self.inside, self.cell)]
        faces = {"front": 1.7 * slope[2], "side": np.abs(slope[0]), "back": -slope[2]}
        if "back" not in V.mask:
            faces["side"] = np.maximum(faces["side"], faces.pop("back"))
        faces["top"] = -slope[1] * .9
        best = np.argmax(np.stack(list(faces.values())), 0)
        half, side = len(self.X) // 2, v.copy()
        side[half:] = np.maximum.accumulate(v[half:][::-1], 0)[::-1]
        side[:half] = np.maximum.accumulate(v[:half], 0)
        ahead = {"front": np.maximum.accumulate(v[:, :, ::-1], 2)[:, :, ::-1], "back": np.maximum.accumulate(v, 2),
                 "top": np.maximum.accumulate(v, 1), "side": side}
        fill = np.full(self.size, -9., np.float32)
        for i, k in enumerate(faces):
            seen = self.hair[k] if k != "top" else np.maximum(self.hair["front"], self.hair["side"])
            here = np.minimum(np.broadcast_to(seen, self.size) - BRIM * u,
                              np.maximum(np.minimum(ahead[k], self.inside + .3 * u), self.inside + .08 * u))
            face = (self.gz > V.q["ear_z"]) & (self.gy < V.chin - .2 * u) & (k == "front")
            fill = np.where(best == i, np.minimum(here, self.agree + np.where(face, .3 * u, .03 * u)), fill)
        low = min(self.S.low, V.chin + .5 * u) - self.gy
        return np.minimum(np.minimum(np.minimum(fill, .1 * u - self.inside), low), self.proof + .12 * u)

    def covers(self, k):
        """How far hair covers each pixel of a view: its best number along the line of sight, before the body."""
        V, u, c = self.V, self.u, self.cell
        free = np.maximum(self.towards(k) - self.through(k, self.dense(V.depth[k])),
                          -self.through(k, signed(np.isfinite(V.depth[k]), .5 * u)))
        g = np.minimum(self.value, free)
        g, across = (g.max(0), self.Z) if k == "side" else (g.max(2).T, self.X)
        y = ((np.arange(V.R) + .5 - self.Y[0]) / c)[:, None]
        x = ((np.arange(2 * V.W) + .5 - V.W - across[0]) / c)[None]
        out = (y < 0) | (y > len(self.Y) - 1) | (x < 0) | (x > len(across) - 1)
        return np.where(out, -9., bilinear(g, y, x))

    def lock(self, k, m, centre, scale):
        """A lock of hair with the outline m in a view: round, its middle at a depth for every row; scale: how
        thick it is against its width."""
        d = away(m, 1.2 * self.u)
        r = np.where(m, soft(np.where(m, ridge(d), 0), 2) / np.maximum(soft(m.astype(float), 2), 1e-6), 1.)
        thick = self.through(k, np.sqrt(np.maximum(d * (2 * r - d), 0)) * scale)
        middle = np.interp(self.Y, np.arange(len(centre)) + .5, centre)[None, :, None]
        off = np.abs((self.gx if k == "side" else self.gz) - middle)
        return np.minimum(self.through(k, signed(m, .5 * self.u)), thick - off)

    def add_rest(self, k):
        """What a view shows and the solid lacks so far: every such spot becomes a lock of its own, rooted in
        what is there."""
        V, u, body = self.V, self.u, np.isfinite(self.V.depth[k])
        m, seen = V.mask[k] & ~self.gone[k], self.covers(k)
        lab = labels(opened(m & (seen < 0), .035 * u))
        n = np.bincount(lab.ravel())
        n[0] = 0
        for i in np.nonzero(n > .02 * u * u)[0]:
            s = lab == i
            if self.doubtful(k, s, n[i], body):
                continue
            whole = joined(s | (m & (seen >= 0) | V.worn[k]) & (away(~s, .4 * u) < .32 * u), s)
            d = away(whole, u)
            depth, ok = self.depths(k, s, s & body, np.sqrt(np.maximum(d * (2 * ridge(d) - d), 0)))
            if not ok.any():
                continue
            c, on_body = lay(np.arange(V.R), depth, ok, .12 * u), (s & body).sum() / s.sum() > .5
            if k == "side":
                new = self.lock(k, whole, c, .8)
                if np.abs(c).max() > .05 * u:
                    new = np.maximum(new, self.lock(k, whole, -c, .8))
            else:
                new = self.lock(k, whole, c, .7 if on_body else 1.5)
            keep = self.keep
            if k == "front" and on_body:
                keep = np.minimum(np.minimum(self.word["front"], self.word["side"] + .3 * u), .03 * u - self.inside)
                keep = np.minimum(keep, self.word["back"]) if "back" in self.word else keep
            keep = keep + .3 * self.cell
            new = np.minimum(blend(self.value, np.minimum(new, keep), .14 * u), keep)
            self.value = np.maximum(self.value, new).astype(np.float32)

    def doubtful(self, k, s, n, body):
        """Whether a spot of a view (n pixels) is better left out: a scrap on the head, the edge of something
        worn, a curl that is made already."""
        V, u, worn = self.V, self.u, self.V.worn[k]
        low = np.nonzero(s.any(1))[0].max() > V.chin + .1 * u
        if (s & body).sum() / n > .6 and not low and n < .15 * u * u:
            return True
        # No picture says how a tip at the back of the side view lies on the back
        if k == "side" and "back" not in V.mask and np.nonzero(s)[1].mean() - V.W < V.q["ear_z"] and n < .25 * u * u:
            return True
        ring = grown(s, 2) & ~s
        if n < .15 * u * u and (ring & worn).sum() > .3 * ring.sum():
            return True
        return any((s & c["pixels"][k]).sum() > .5 * n for c in self.curls if k in c["pixels"])

    def depths(self, k, s, hold, thick):
        """Where along the line of sight the middle of a spot lies in every row, and in which rows that is
        known. hold: its pixels before the body; thick: half its thickness."""
        V, W, deep = self.V, self.V.W, self.V.depth[k]
        out, ok, side = np.zeros(V.R), np.zeros(V.R, bool), V.mask["side"] & ~self.P.tail["side"]
        zm = np.interp(np.arange(V.R) + .5, self.S.rows, self.S.zm)
        far = lambda line: np.nonzero(line)[0].mean() - W < V.q["ear_z"]
        for y in np.nonzero(s.any(1))[0]:
            q, b, t = s[y], hold[y], thick[y][s[y]].max()
            on_body = b.sum() > .5 * q.sum()
            over = lambda share: np.median(deep[y][b]) + share * t
            if k == "side":
                # As far out as the view from that end has hair in this row: the back's behind the ear, the front's before it
                o = V.mask["front"][y] if not far(q) else V.mask["back"][y] if "back" in V.mask else None
                if o is None:
                    v = over(.6) if b.any() else 0.
                else:
                    run = [(max(i - W, 0), j - W) for i, j in zip(*spans(o | o[::-1])) if j > W]
                    if not run:
                        continue
                    a, e = run[0]
                    v = 0. if a <= 0 else min(a + t, (a + e) / 2)
                    v = max(v, over(.6)) if on_body else v
            else:
                v = over(.6) if on_body else zm[y] if k == "front" else -zm[y]
                v = v if k == "front" else -v
                run = [(i - W, j - W) for i, j in zip(*spans(side[y]))]
                if run:             # where the side view has hair
                    a, e = min(run, key=lambda f: max(f[0] - v, v - f[1], 0))
                    v = np.clip(v, a + min(t, (e - a) / 2), e - min(t, (e - a) / 2))
                if k == "front" and on_body:        # over the cheek, whatever the side view says
                    v = max(v, over(.35))
            out[y], ok[y] = v, True
        return out, ok

    def even(self, v):
        """Small bumps and shreds of the surface taken off, nowhere by more than a little."""
        (s, most), u = EVEN, self.u
        a = b = np.clip(v, -.2 * u, .2 * u)
        r = int(np.ceil(2.5 * s * u / self.cell))
        w = np.exp(-.5 * (np.arange(-r, r + 1) * self.cell / (s * u)) ** 2)
        w /= w.sum()
        for x in range(3):
            p = np.moveaxis(np.pad(b, [(r, r) if i == x else (0, 0) for i in range(3)], "edge"), x, 0)
            b = np.moveaxis(sum(c * p[j:j + a.shape[x]] for j, c in enumerate(w)), 0, x)
        return np.where(np.abs(v) < .19 * u, np.clip(b, a - most * u, a + most * u), v).astype(np.float32)

    def shorn(self, v):
        """Without shreds: what is thinner than three cells, and narrow strips that lie on the skin."""
        on, body, n = v > 0, self.inside > 0, self.size

        def every(m, r, join):
            """Every cell joined with its neighbours no farther than the root of r."""
            p, out, near = np.pad(m, 2), m.copy(), range(-2, 3)
            for a, b, c in ((a, b, c) for a in near for b in near for c in near if a * a + b * b + c * c <= r):
                join(out, p[2 + a:n[0] + 2 + a, 2 + b:n[1] + 2 + b, 2 + c:n[2] + 2 + c], out=out)
            return out

        open_ = lambda m, r: every(every(m, r, np.logical_and), r, np.logical_or)
        close = every(every(on, 2, np.logical_or), 2, np.logical_or)
        wide = open_(on | body & close, 5) | (self.inside < -.16 * self.u)
        return np.where(on & ~(open_(on | body, 2) & wide), np.minimum(v, -.1 * self.cell), v).astype(np.float32)

    def whole(self, v):
        """No hole in the hair on top of the head: skin that hair closes in on all sides there, seen from above, is
        under a thin layer of it. No picture looks down on that place."""
        u, head = self.u, self.inside > 0
        there, top = head.any(1), head.argmax(1)
        rows = np.arange(self.size[1])[None, :, None]
        hair = ((v > 0) & (rows <= top[:, None])).any(1)
        crown = there & (self.Y[top] < self.Y[top[there].min()] + CROWN * u)
        hole = labels(there & ~hair)
        bad = np.unique(hole[there & ~hair & ~crown])       # it goes on down the head: the face, or a parted hair
        hole = grown(crown & ~hair & ~np.isin(hole, bad), 1) & crown
        inside = self.inside + np.minimum(self.Y, 0)[None, :, None]         # (above the pictures it knows no height)
        thin = np.minimum(inside + THIN * u, .1 * u - inside)
        return np.where(hole[:, None] & (rows <= top[:, None] + 2), np.maximum(v, thin), v).astype(np.float32)

    def surface(self, most):
        """The solid's surface in at most so many triangles: points and triangles. What lies on the skin, where
        nobody sees it, takes few of them."""
        p, q = nets(self.value, self.lo, self.cell)
        p, t = biggest(p, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])[:, ::-1])
        n, middle, u = outward(p, t)[0], p[t].mean(1), self.u
        d = self.deep(middle)
        inner = (d > -.05 * u) & (self.deep(middle - n * .1 * u) < d)
        return reduce(p, t, most, np.where(inner, .05, 1.))

    def outside(self, x, t):
        """The points of the surface with those facets pushed out that cut below the skin between their corners."""
        u, x = self.u, x.copy()
        places = np.array([(1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6), (.48, .48, .04),
                           (.04, .48, .48), (.48, .04, .48)])
        slope = lambda q: np.stack([self.deep(q + e) - self.deep(q - e) for e in np.eye(3) * .15 * u], 1)
        unit = lambda g: g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        f = t[(outward(x, t)[0] * unit(slope(x[t].mean(1)))).sum(1) < -.35]
        for _ in range(5):
            q = np.einsum("bc,fcd->fbd", places, x[f])
            d = self.deep(q.reshape(-1, 3)).reshape(q.shape[:2]).max(1)
            low = np.clip(d + .035 * u, 0, .08 * u)
            low[(d > .2 * u) | (q[:, 0, 1] > self.S.low)] = 0
            if not (low > 0).any():
                break
            push = np.zeros(len(x))
            np.maximum.at(push, f.ravel(), np.repeat(low, 3))
            x -= unit(slope(x)) * push[:, None]
        return x


def biggest(p, t, least=.02):
    """Without loose crumbs: the pieces with at least this share of the triangles of the largest one."""
    root = np.arange(len(p))
    while True:
        m, new = np.minimum(np.minimum(root[t[:, 0]], root[t[:, 1]]), root[t[:, 2]]), root.copy()
        for i in range(3):
            np.minimum.at(new, t[:, i], m)
        while (new[new] != new).any():
            new = new[new]
        if (new == root).all():
            break
        root = new
    n = np.bincount(root[t[:, 0]], minlength=len(p))
    used, t = np.unique(t[(n >= least * n.max())[root[t[:, 0]]]], return_inverse=True)
    return p[used], t.reshape(-1, 3)


# ------------------------------------------------------------------ few triangles

def ranges(start, count):
    """The numbers start..start+count of every line, one after the other, and the line each belongs to."""
    who = np.repeat(np.arange(len(count)), count)
    return np.repeat(start, count) + np.arange(len(who)) - np.repeat(np.cumsum(count) - count, count), who


def quadrics(x, t, w):
    """For every point the squared distance to the planes of its triangles, by their areas: ten numbers."""
    n = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    l = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(l, 1e-15)
    h, w = np.concatenate([n, -(n * x[t[:, 0]]).sum(1, keepdims=True)], 1), l[:, 0] / 2 * w
    q = w[:, None] * np.stack([h[:, i] * h[:, j] for i in range(4) for j in range(i, 4)], 1)
    return np.stack([sum(np.bincount(t[:, c], q[:, k], len(x)) for c in range(3)) for k in range(10)], 1)


def price(x, Q, a, b, shape):
    """What the collapse of each edge costs, and where its point goes."""
    middle = (x[a] + x[b]) / 2
    xx, xy, xz, xw, yy, yz, yw, zz, zw, ww = (Q[a] + Q[b]).T
    hold = .01 * (xx + yy + zz) / 3 + 1e-12
    A, B, C = xx + hold, yy + hold, zz + hold
    r0, r1, r2 = hold * middle[:, 0] - xw, hold * middle[:, 1] - yw, hold * middle[:, 2] - zw
    c0, c1, c2 = B * C - yz * yz, xz * yz - xy * C, xy * yz - xz * B
    d = A * c0 + xy * c1 + xz * c2
    d = np.where(np.abs(d) < 1e-30, 1e-30, d)
    best = np.stack([(c0 * r0 + c1 * r1 + c2 * r2) / d,
                     (c1 * r0 + (A * C - xz * xz) * r1 + (xy * xz - A * yz) * r2) / d,
                     (c2 * r0 + (xy * xz - A * yz) * r1 + (A * B - xy * xy) * r2) / d], 1)
    size = ((x[a] - x[b]) ** 2).sum(1)
    best = np.where((((best - middle) ** 2).sum(1) > 2.25 * size)[:, None], middle, best)
    X, Y, Z = best.T
    e = (xx * X * X + yy * Y * Y + zz * Z * Z + ww
         + 2 * (xy * X * Y + xz * X * Z + yz * Y * Z + xw * X + yw * Y + zw * Z))
    return np.maximum(e, 0) + .01 * shape * size * size, best


def edges(t, n):
    """Every edge once, as the number a * n + b of its points a < b, with the triangle on each side."""
    k = (np.minimum(t, t[:, [1, 2, 0]]).astype(np.int64) * n + np.maximum(t, t[:, [1, 2, 0]])).ravel()
    o = np.argsort(k, kind="stable")
    k, f = k[o], np.repeat(np.arange(len(t)), 3)[o]
    first = np.nonzero(k[1:] == k[:-1])[0]
    first = first[np.concatenate([[True], np.diff(first) > 1])]
    return k[first], f[first], f[first + 1]


def reduce(x, t, target, weight, flip=.2, shape=1e-3, more=0.):
    """A closed surface with few triangles: again and again the edges that are missed least collapse, many at
    once (Garland and Heckbert). weight: how much each triangle's place counts; flip: how little a triangle's
    normal may agree with what it was; shape: how much long edges cost; more: what else holds the points, as quadrics()."""
    x, t = np.asarray(x, float).copy(), np.asarray(t).copy()
    n, Q, rng = len(x), quadrics(x, t, weight) + more, np.random.default_rng(0)
    dirty, rounds, loose = np.ones(n, bool), 0, 0
    old, cost, best, failed = np.zeros(0, np.int64), np.zeros(0), np.zeros((0, 3)), np.zeros(0, bool)
    while len(t) > target:
        rounds += 1
        key, _, _ = edges(t, n)
        a, b = key // n, key % n
        # Only the edges round what moved are reckoned anew
        new, w = dirty[a] | dirty[b], np.searchsorted(old, key)
        c, p, bad = np.empty(len(key)), np.empty((len(key), 3)), np.zeros(len(key), bool)
        c[~new], p[~new], bad[~new] = cost[w[~new]], best[w[~new]], failed[w[~new]]
        if new.any():
            c[new], p[new] = price(x, Q, a[new], b[new], shape)
        old, cost, best, failed = key, c, p, bad
        dirty[:] = False
        left = int((~bad).sum())
        if left < 1:
            if loose == 3:
                break
            loose += 1
            flip *= .5
            failed[:] = False
            continue
        c = np.where(bad, np.inf, c * (1 + .02 * rng.random(len(c))))
        # Edges that are cheaper than all others near them
        low = np.full(n, np.inf)
        np.minimum.at(low, a, c)
        np.minimum.at(low, b, c)
        near = low.copy()
        np.minimum.at(near, a, low[b])
        np.minimum.at(near, b, low[a])
        need = (len(t) - target + 1) // 2
        j = min(left - 1, max(int(left * (.7 if len(t) > 4 * target else .35)), 12))
        s = np.nonzero(~bad & (c <= near[a]) & (c <= near[b]) & (c <= np.partition(c, j)[j]))[0]
        s = s[np.argsort(c[s])][:need + 4]
        good = foldless(key, n, a, b, s) & upright(x, t, a[s], b[s], p[s], flip)
        failed[s[~good]] = True
        s = s[good][:need]
        if not len(s):
            continue
        keep, gone, touched, to = a[s], b[s], np.zeros(n, bool), np.arange(n)
        x[keep] = p[s]
        Q[keep] += Q[gone]
        touched[keep] = touched[gone] = True
        touched[t[touched[t].any(1)]] = True
        to[gone] = keep
        t = to[t]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        dirty[keep] = True
        failed[touched[old // n] | touched[old % n]] = False
        if rounds % 12 == 0:            # points that are gone are forgotten
            live = np.zeros(n, bool)
            live[t] = True
            new, ka, kb = np.cumsum(live) - 1, old // n, old % n
            o, m = live[ka] & live[kb], int(live.sum())
            old, cost, best, failed = new[ka[o]] * m + new[kb[o]], cost[o], best[o], failed[o]
            x, Q, t, dirty, n = x[live], Q[live], new[t], dirty[live], m
    used, t = np.unique(t, return_inverse=True)
    return x[used], t.reshape(-1, 3)


def foldless(key, n, a, b, s):
    """Which of the edges s may collapse: both ends have exactly two neighbours in common, else the surface
    would fold up."""
    ends = np.zeros(n, bool)
    ends[a[s]] = ends[b[s]] = True
    e = ends[a] | ends[b]
    both = np.sort(np.concatenate([key[e], b[e] * n + a[e]]))
    src, dst = both // n, both % n
    of = lambda v: ranges(np.searchsorted(src, v), np.searchsorted(src, v, "right") - np.searchsorted(src, v))
    (i, wi), (j, wj) = of(a[s]), of(b[s])
    k = np.sort(np.concatenate([wi * n + dst[i], wj * n + dst[j]]))
    return np.bincount(k[1:][k[1:] == k[:-1]] // n, minlength=len(s)) == 2


def upright(x, t, a, b, p, flip):
    """Which of the edges a-b may collapse to the points p: no triangle turns over or becomes a needle."""
    good, ends = np.ones(len(a), bool), np.zeros(len(x), bool)
    ends[a] = ends[b] = True
    near = t[ends[t].any(1)]
    order = np.argsort(near.ravel(), kind="stable")
    at, cross = near.ravel()[order], lambda q: np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    for end, other in ((a, b), (b, a)):
        first = np.searchsorted(at, end)
        i, w = ranges(first, np.searchsorted(at, end, "right") - first)
        f, k = order[i] // 3, order[i] % 3
        o = ~(near[f] == other[w][:, None]).any(1)
        f, k, w = f[o], k[o], w[o]
        q = x[near[f]]
        before = cross(q)
        q[np.arange(len(q)), k] = p[w]
        after, size = cross(q), np.max(np.stack([((q[:, i] - q[:, (i + 1) % 3]) ** 2).sum(1) for i in range(3)]), 0)
        la, lb = np.linalg.norm(after, axis=1), np.linalg.norm(before, axis=1)
        good[w[((after * before).sum(1) < flip * la * lb) | (la < .02 * size)]] = False
    return good
