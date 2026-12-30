"""The surface of flat hair laid out as a disc: its middle is the crown, every way out from there runs down the
head on one side, and the distance from the middle is the way along the hair.
"""
import numpy as np

from hair_pixels import away, bilinear, drop, grown, joined, labels, nearest_surface, signed
from hair_views import spans
from sheet import blur, closed, opened, soft

STEP = .025             # a pixel of the disc, in units
CALM = 2.5              # pixels over which the surface's direction is evened out: it decides which picture is asked
OVER = .08              # how far above the skin the hair lies at least, in units
THIN = .05              # and the thin layer beside it

smooth = lambda t: t * t * (3 - 2 * t)


class Skull:
    """The bald head as rings: `R` how far it reaches from the middle line, for every row of the shell and every
    turn (361, from the back round to the back), `cz` the middle line; and `up` its highest row from above."""
    def __init__(self, V, S):
        self.V, self.S, u = V, S, V.u
        self.u, self.last = u, V.chin + .35 * u         # lower down it is the neck
        p, t, turns = V.body, V.bald, np.linspace(-np.pi, np.pi, 361)
        lo, hi = p[t][:, :, 1].min(1), p[t][:, :, 1].max(1)
        self.R, self.cz = np.zeros((len(S.rows), 361)), np.full(len(S.rows), np.nan)
        for i, r in enumerate(S.rows):
            if r > self.last + .2 * u:
                break
            v = p[t[(lo < r) & (hi >= r)]]
            if len(v):
                self.cz[i] = (v[:, :, 2].min() + v[:, :, 2].max()) / 2
                self.R[i] = self.ring(v, r, self.cz[i], turns)
        g, ok = np.arange(len(S.rows)), ~np.isnan(self.cz)
        self.cz = np.interp(g, g[ok], self.cz[ok])
        head = t[p[t][:, :, 1].min(1) < V.chin]
        self.up = -nearest_surface(p[:, 0] + V.W, p[:, 2] + V.W, -p[:, 1], head, (2 * V.W, 2 * V.W))
        self.up[~np.isfinite(self.up)] = 9e9

    @staticmethod
    def ring(v, row, middle, turns):
        """How far the triangles v reach at a row, for every turn round the middle: the row cuts them in short
        lines, and a ray meets the farthest of those."""
        s, cut, at = v[:, :, 1] - row, [], []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            c = (s[:, a] < 0) != (s[:, b] < 0)
            w = np.where(c, s[:, a] / np.where(c, s[:, a] - s[:, b], 1), 0)
            cut.append(c)
            at.append((v[:, a] + (v[:, b] - v[:, a]) * w[:, None])[:, [0, 2]])
        ends = np.stack(at, 1)[np.stack(cut, 1)].reshape(-1, 2, 2) - (0, middle)
        p, e = ends[:, 0], ends[:, 1] - ends[:, 0]
        x, z = np.sin(turns)[:, None], np.cos(turns)[:, None]
        d = x * e[:, 1] - z * e[:, 0]
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        far, on = (p[:, 0] * e[:, 1] - p[:, 1] * e[:, 0]) / d, (p[:, 0] * z - p[:, 1] * x) / d
        r = np.where((far > 0) & (on >= -1e-6) & (on <= 1 + 1e-6), far, 0).max(1)
        return np.interp(turns, turns[r > 0], r[r > 0]) if (r > 0).any() else r

    def lift(self, p, by):
        """How to move points so that they lie at least `by` outside the head: aside or up, whichever is less."""
        V, S, x = self.V, self.S, p[..., 0]
        z = p[..., 2] - np.interp(p[..., 1], S.rows, self.cz)
        a = np.arctan2(x, z)
        need = bilinear(self.R, np.interp(p[..., 1], S.rows, np.arange(len(S.rows))), (a + np.pi) / (2 * np.pi) * 360)
        need = np.where(need > 0, need + by, 0) * np.clip((self.last - p[..., 1]) / (.2 * self.u), 0, 1)
        at = lambda v: np.clip((v + V.W).astype(int), 0, 2 * V.W - 1)
        aside, up = need - np.hypot(x, z), p[..., 1] - (self.up[at(p[..., 2]), at(x)] - by)
        inside, m = (aside > 0) & (up > 0), np.zeros(p.shape)
        side = inside & (aside <= up)
        m[..., 0], m[..., 2] = np.where(side, np.sin(a) * aside, 0), np.where(side, np.cos(a) * aside, 0)
        m[..., 1] = np.where(inside & ~side, -up, 0)
        return m


class Chart:
    """For every pixel of the disc: `ok` whether it lies on the surface, `p` its place, `n` the direction it looks
    in, `angle` its turn round the head (0 is ahead), `view` how directly each view sees it (0: hidden by the
    body) and in which column, `hair` its distance to the edge of the hair, in pixels, positive inside."""
    def __init__(self, H, at):
        """H: a hair_trace.Known; at: places of the surface for turns and sections of the shell."""
        self.H, self.V, self.S, self.P, S, u = H, H.V, H.S, H.P, H.S, H.V.u
        self.u, self.step = u, STEP * u
        # How far the sections lie from the crown along every turn, and from that the section of every pixel
        turns, g = np.linspace(-np.pi, np.pi, 361), np.arange(len(S.rows))
        p = at(turns[None], g[:, None])
        first = np.hypot(p[:1, :, 0] - p[0, :, 0].mean(), p[:1, :, 2] - p[0, :, 2].mean())
        far = np.concatenate([first, np.linalg.norm(np.diff(p, axis=0), axis=2)]).cumsum(0)
        m = int(far.max() / self.step) + 3
        section = np.stack([np.interp(np.arange(m + 1) * self.step, f, g, right=1e6) for f in far.T], 1)
        y, x = np.mgrid[-m:m + 1, -m:m + 1] * 1.
        self.angle = np.arctan2(x, y)
        i = bilinear(section, np.clip(np.hypot(x, y), 0, m - .001), (self.angle + np.pi) / (2 * np.pi) * 360)
        self.ok = i < len(g) - 1
        self.p = at(self.angle, np.where(self.ok, i, len(g) - 1))
        self.n = self.directions()
        self.view = self.looks()
        self.hair = self.edge()

    def directions(self):
        p, S, ok = self.p, self.S, self.ok
        n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
        out = p - np.stack([np.interp(p[..., 1], S.rows, S.xc), p[..., 1] - .3 * self.u * np.sign(p[..., 1] - S.yc),
                            np.interp(p[..., 1], S.rows, S.zm)], -1)
        s = np.sign((n * out).sum(-1))
        n *= np.where(s == 0, 1, s)[..., None]
        n = np.stack([soft(np.where(ok, n[..., i], 0), CALM) for i in range(3)], -1)
        n /= np.maximum(soft(ok.astype(float), CALM), 1e-6)[..., None]
        return n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)

    def looks(self):
        """For every view: how directly it sees each place, 0 where the body hides it, and the place's column."""
        V, u, p, n, out = self.V, self.u, self.p, self.n, {}
        for k in V.mask:
            side, sign = k == "side", 1 if k == "front" else -1
            col = (p[..., 2] if side else p[..., 0]) + V.W - .5
            deep = V.depth[k][np.clip(p[..., 1].astype(int), 0, V.R - 1), np.clip((col + .5).astype(int), 0, 2 * V.W - 1)]
            near, face = (np.abs(v[..., 0]) if side else v[..., 2] * sign for v in (p, n))
            out[k] = np.where(deep > near + .04 * u, 0, np.maximum(face, 0)), col
        return out

    def allowed(self, k):
        """Where a view lets hair be: hair, what is worn on it, and the thin lines and gaps between the two."""
        V, u, m = self.V, self.u, self.V.may(k)
        m = m & (V.mask[k] | (np.arange(V.R)[:, None] < V.q["ear"]["bottom"][1]))         # a collar ends it
        return closed(m, .04 * u) | closed(m, .15 * u) & V.on[k] & ~V.skinny[k]

    def region(self):
        """Where hair lies on the surface, in one piece with the crown, without small holes."""
        u, s = self.u, self.step
        m = opened(((self.hair > 0) | (self.p[..., 1] < self.S.top + .35 * u)) & self.ok, max(1, .03 * u / s))
        c, crown = len(m) // 2, np.zeros_like(m)
        crown[c - 2:c + 3, c - 2:c + 3] = True
        return ~drop(~joined(m, crown), (.25 * u / s) ** 2)

    def picture(self, T, exact=6.):
        """The hair's colours (linear) on the disc, and how sure they are; exact: see hair_tint.Tint.look."""
        on = self.ok & (self.hair > -.1 * self.u)
        c, sure = np.zeros((*on.shape, 3)), np.zeros(on.shape)
        c[on] = T.look(self.p[on], self.n[on], exact)
        sure[on] = T.known(self.p[on], self.n[on])
        return c, sure

    def at(self, q, a=None):
        """The place in space (or what else the picture a says) of points of the disc."""
        return bilinear(self.p if a is None else a, q[:, 0], q[:, 1])


class Outer(Chart):
    """The surface of the hair of the head, nowhere inside the head. hanging: the sides (1, -1) where a lock hangs
    before the ear; tips: the row where the cap ends in pointed locks over hair that falls on down the back."""
    def __init__(self, H, hanging=(), tips=None):
        self.hanging, self.tips = hanging, tips
        moves = [f for f in (beside_face(H), beside_ear(H)) if f]

        def at(a, i):
            p = H.S.at(a, i)
            for f in moves:
                p = f(p)
            return p + H.skull.lift(p, OVER * H.u)

        super().__init__(H, at)

    def edge(self):
        """Hair is where every view that sees the place says so; those that see it at a slant are taken less
        exactly."""
        V, u, p, n, tail, S = self.V, self.u, self.p, self.n, self.P.tail, self.S
        row, low, total, count = p[..., 1] - .5, np.full(p.shape[:2], 9e9), 0, 1e-9
        side = signed(self.allowed("side") & ~tail["side"], 1.2 * u)
        # What hides the back: there as far down as the side view shows hair at the back of the head
        zm, hb = (np.interp(p[..., 1], S.rows, v) for v in (S.zm, S.hb))
        behind = bilinear(side, row, np.maximum(p[..., 2], zm - .85 * hb) + V.W - .5)
        for k, (f, col) in self.view.items():
            v = bilinear(side if k == "side" else signed(self.allowed(k), 1.2 * u), row, col)
            if k != "side":                 # an ear or the tail before it hides what is there
                past = (p[..., 2] < V.q["ear_z"] + .05 * u) | (k == "back")
                ear = (bilinear(self.ear(k).astype(float), row, col) > .4) & past
                hidden = ear | (bilinear(tail[k].astype(float), row, col) > .4)
                if k == "back":
                    f, v = np.maximum(f, np.maximum(-n[..., 2], 0) * hidden), np.where(hidden, behind, v)
                else:
                    f = f * ~hidden
            low = np.where(f > .14, np.minimum(low, v + np.where(f >= .5, 0, (.5 - f) * .35 * u)), low)
            if k == "side":                 # under the ear hair reaches no further than a little
                low = np.where((f < .14) & (np.abs(n[..., 0]) > .5), np.minimum(low, v + .06 * u), low)
            w = (f + .01) ** 4
            total, count = total + w * v, count + w
        if "back" not in V.mask:
            w = np.maximum(-n[..., 2], 0) ** 4
            low = np.where(w > .02, np.minimum(low, behind), low)
            total, count = total + w * behind, count + w
        low = np.where(low > 8e9, total / count, low)
        for sx in self.hanging:
            there = (p[..., 0] * sx > 0) & (p[..., 2] > V.q["ear_z"] - .35 * u)
            low = np.where(there, np.minimum(low, V.chin + .02 * u - p[..., 1]), low)
        if self.tips is not None:
            a, start = np.abs(self.angle), 1.75
            wide = np.interp(self.tips - .1 * u, S.rows, S.hx)
            w = (np.pi - a) / (np.pi - start) * max(2, round((np.pi - start) * wide / (.6 * u)))
            edge = self.tips + (.34 * (1 - 2 * np.abs(w - np.round(w))) + .02) * u
            there = (a > start) & (p[..., 1] > self.tips - .45 * u)
            low = np.where(there, np.minimum((edge - p[..., 1]) * .8, .4 * u), low)
        # A ledge that no view sees straight is hair where there is hair above and below it
        best = np.max([np.maximum(f, 0 if "back" in V.mask else -n[..., 2]) for f, _ in self.view.values()], 0)
        on = (low > 0) & self.ok
        low = np.where(closed(on, .16 / self.step * u) & self.ok & (best < .35) & ~on, 1., low)
        return np.where(self.ok, low, -9.)

    def ear(self, k):
        """The skin of the ear in a view, as the picture and as the body have it."""
        V, u, e = self.V, self.u, self.V.ear_of(k)
        if not e.any():
            return e
        more = V.skinny[k] & ~V.mask[k] & (away(~e, .5 * u) < .45 * u) & ~np.isfinite(V.skulls[k])
        return grown(e, .06 * u) | joined(grown(e, .12 * u) | more, e)

    def region(self):
        """Hair in one piece with the crown; what is open in the middle of it is closed, unless it is an ear."""
        m = super().region()
        lab = labels(~(m & self.ok))
        rim = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[~self.ok]]))
        hole = (lab > 0) & ~np.isin(lab, rim)
        if not hole.any():
            return m
        e = self.V.ear_of("side")
        e = grown(e, .05 * self.u) if e.any() else e
        ear = bilinear(e.astype(float), self.p[..., 1] - .5, self.view["side"][1]) > .5
        n, k = (np.bincount(lab[q], minlength=lab.max() + 1) for q in (hole, hole & ear))
        return m | hole & ~((k > .25 * n) & (n > 0))[lab]


def beside_face(H):
    """Where the front view shows hair beside the face and the side view shows the face, the hair lies further
    back: as far ahead as the side view has the edge of it. How to move points for that; None if nowhere."""
    V, u, W, R = H.V, H.u, H.V.W, H.V.R
    e, y = V.ear_of("side"), np.arange(R)
    side = closed(V.may("side") & ~H.P.tail["side"] | (grown(e, .1 * u) if e.any() else e), .12 * u)
    front, body = closed(V.may("front"), .05 * u), np.isfinite(V.depth["side"])
    ahead, inner, gap = np.full(R, 9e9), np.full((2, R), np.nan), .08 * u
    for r in range(int(H.S.top), min(R, int(min(H.S.low, V.chin + .5 * u)) + 1)):
        # From the outside inwards to the first real gap: the face
        for j, line in enumerate((front[r, W:], front[r, :W][::-1])):
            on = np.nonzero(line)[0]
            if len(on):
                k = np.nonzero(np.diff(on) > gap)[0]
                first = on[k[-1] + 1] if len(k) else on[0]
                inner[j, r] = first if first > gap else np.nan
        if np.isnan(inner[:, r]).all():
            continue
        a, b = (q - W for q in spans(side[r]))
        ok = (b - a > .05 * u) & (a < V.q["ear_z"] + .6 * u)
        if ok.any() and body[r, min(b[ok].max() + W + 1, 2 * W - 1):].sum() > .12 * u:
            ahead[r] = b[ok].max()
    known = np.nonzero(ahead < 8e9)[0]
    if not len(known):
        return None
    # Evened out, and running out above
    k, r = np.arange(known[0], known[-1] + 1), int(.12 * u)
    g = np.pad(np.interp(k, known, ahead[known]), r, "edge")
    g = blur(np.lib.stride_tricks.sliding_window_view(g, 2 * r + 1).max(1)[:, None], .1 * u, 0)[:, 0]
    ahead[k] = g
    ahead = np.minimum(ahead, np.min(np.where(y < k[:, None], g[:, None] + 1.2 * (k[:, None] - y), 9e9), 0))
    ahead[y > k[-1]] = g[-1]
    face = np.zeros((2, R))
    for j in (0, 1):
        ok = np.nonzero(~np.isnan(inner[j]))[0]
        if len(ok):
            above = np.maximum(max(ok[0], k[0]) - y, 0)
            face[j] = blur(np.interp(y, ok, inner[j][ok])[:, None], .08 * u, 0)[:, 0] + 1.5 * above

    def moved(p):
        x, y, z = np.moveaxis(p, -1, 0)
        r, q = np.clip(y, 0, R - 1.001).astype(int), p.copy()
        t = smooth(np.clip((np.abs(x) - np.where(x > 0, face[0][r], face[1][r]) + .3 * u) / (.3 * u), 0, 1))
        q[..., 2] = np.where(z > ahead[r], z * (1 - t) + ahead[r] * t, z)
        return q

    return moved


def beside_ear(H):
    """Ahead of an ear that the front view shows, the hair lies nearer to the head than the ear does. How to move
    points for that; None if there is no such ear."""
    V, u, W, R = H.V, H.u, H.V.W, H.V.R
    ear = V.ear_of("front") & ~V.mask["front"] & ~V.worn["front"]
    y, most = np.arange(R), np.full((2, R), 9e9)
    for j, m in enumerate((ear[:, W:], ear[:, :W][:, ::-1])):
        ok = np.nonzero(m.any(1))[0]
        if len(ok):                     # evened out, and running out above and below the ear
            v, far = np.interp(y, ok, m[ok].argmax(1) + .02 * u), np.maximum(ok[0] - y, y - ok[-1])
            most[j] = np.where(far > .8 * u, 9e9, blur(v[:, None], .05 * u, 0)[:, 0] + np.maximum(far, 0) * .9)
    if (most > 8e9).all():
        return None

    def moved(p):
        x, y, z = np.moveaxis(p, -1, 0)
        r, a, q = np.clip(y, 0, R - 1.001).astype(int), np.abs(x), p.copy()
        far, t = np.where(x > 0, most[0][r], most[1][r]), np.clip((z - V.q["ear_z"] + .02 * u) / (.14 * u), 0, 1)
        q[..., 0] = np.sign(x) * np.where(a > far, a * (1 - t) + far * t, a)
        return q

    return moved


class Under(Chart):
    """A thin layer on the skin: hair the views show and the outer layer leaves open. rest: its pixels in every
    view; grow: how far around them it goes on, under the hair; least: a smaller piece is none. In units."""
    def __init__(self, H, rest, grow=.22, least=.07):
        self.grow, self.least = grow, least
        self.rest, S, K, g = rest, H.S, H.skull, np.arange(len(H.S.rows))
        last = int(np.searchsorted(S.rows, K.last - .2 * H.u))

        def at(a, i):
            a, i = np.broadcast_arrays(a, i)
            r = bilinear(K.R, np.minimum(i, last), (a + np.pi) / (2 * np.pi) * 360)
            r = np.where(r > 0, r + THIN * H.u, 1e-3)
            return np.stack([np.sin(a) * r, np.interp(i, g, S.rows), np.interp(i, g, K.cz) + np.cos(a) * r], -1)

        super().__init__(H, at)

    def edge(self):
        """Hair is where a view that looks at the place about as straight as any other shows some of the rest."""
        u, p, out = self.u, self.p, np.full(self.ok.shape, -9.)
        best = np.max([f for f, _ in self.view.values()], 0)
        for k, (f, col) in self.view.items():
            if self.rest[k].any():
                v = np.minimum(signed(self.allowed(k), .6 * u), self.grow * u - away(~self.rest[k], .5 * u))
                v = bilinear(v, p[..., 1] - .5, col)
                out = np.where((f > .3) & (f > best - .25), np.maximum(out, v), out)
        return np.where(self.ok & (p[..., 1] < self.H.skull.last), out, -9.)

    def region(self):
        u, s = self.u, self.step
        m = opened((self.hair > 0) & self.ok, max(1, .025 * u / s))
        return drop(~drop(~m, (.15 * u / s) ** 2), self.least * u * u / s ** 2)
