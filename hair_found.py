"""Hair of single locks which the program finds by itself: hair_lines.py tells the areas of the pictures, here each of
them becomes a closed body on a round base, and all of them one closed skin (hair_weld.py).

Every lock is taken from the view that sees it best. Its two edges lie on the rounded shell of the hair (hair_views.Shell),
deeper at the root, where its neighbours cover it, and further out towards the point.
"""
import numpy as np

import hair_lines
from cage import orient
from hair_pixels import away, opened
from hair_fit import drawn, seen as shown
from hair_strands import SINK, Base, body, three, under
from hair_views import ROUND
from hair_weld import tangled, whole

# The base, as a share of the shell, by how far below the top of the hair: far inside where the locks lie thick on it
BASE = np.array([(.5, .3), (.67, .55), (.85, .68), (1.1, .73), (1.4, .76), (1.7, .8)])
# A lock along its way, from the crown (0) to its point (1): how wide it is, as a share of its greatest width, and how
# far out its edges lie, as a share of the shell: the points lie on the roots of the locks which reach further
ALONG = np.array([0, .15, .4, .6, .8, .92, 1])
LEAF = np.array([.35, .55, 1, .97, .72, .4, 0])
OUT = np.array([.4, .55, .8, .91, 1., 1.05, 1.1])
WIDEST = .95            # a lock is no wider, in units
DIM = .74, .86           # what is darker than this share of the middle light lies in the shade: anywhere, and below the eyes
NEAR_BY = .06           # the base keeps so far aside from bare skin, in units
KEEL = .4               # how far its inner side reaches towards the middle of the head, so that nothing is hollow below it
STIFF = .1              # how much a lock would rather bend one way only
THICK = .3              # how high the middle of a lock lies above its edges, as a share of its width
COVER = .05             # how far the base lies outside the bald head, in units; the locks a little further
SIDES = 14              # corners of a ring of the base
EDGE = .02              # how far the locks reach under each other, in units
DRAWN = .025            # how clearly the pictures draw locks: the share that long ones are of the hair, times how dark their lines are
MOST, SOFT = .7, .015   # where more than MOST of the hair is long locks, lines as weak as this will do: a picture in soft light
SHADE = .52             # how light the darker colour is, as a share of the hair's own
SAME = .12              # two locks at one place show the same when they lie so near to each other, in units
SHOWN = .035            # a lock is worth building when the views show so much of it, in units squared
NECK = .3               # so far behind the middle the back view tells of the locks in the shade
ASTRAY = .5             # a lock is wrong when so much of what a view shows of it lies where the picture has bare skin
MEET = .66              # further to the side than this share of the shell another view sees a lock better
FLAT, NEAR = .9, .94    # places further out lie no deeper than here, of locks that stand out and of others
KNOT = .36              # the size of the ball in the crown on which all locks start, in units
AXIS = {"front": (0, 0, 1.), "back": (0, 0, -1.), "side": (1., 0, 0)}


def clear(V, S):
    """The locks of every view if the pictures really draw locks: long ones, with dark lines between them. Else None:
    a hair of large flat faces, or a braid, has no such lines."""
    seen, rows = {k: hair_lines.strips(V, S, k)[0] for k in V.mask}, []
    for k, locks in seen.items():
        v = hair_lines.valleys(V.pic[k], V.mask[k], max(1., hair_lines.FINE * V.u)) if locks else None
        for s in locks:
            rows.append((s.size, s.long > 2 * s.wide, np.median(v[s.on & (away(s.on, 2) <= 1)])))
    if not rows:
        return None
    size, long, line = np.array(rows, float).T
    size /= size.sum()
    much = (size * long).sum()
    return seen if much * (size * line).sum() > (SOFT if much > MOST else DRAWN) else None


class Made:
    """A lock which no picture shows, as hair_lines.Strip gives those of the pictures: straight down from `start` to `tip`."""
    view, up, mid, far = "back", False, 1., None

    def __init__(self, start, tip, wide, dim, light):
        self.tip, self.wide, self.dim, self.light, self.long = tip, wide, dim, light, float(np.linalg.norm(tip - start))
        self.size, self.at = .6 * wide * self.long, (start + tip) / 2
        self.rings = [(c - (half, 0), c + (half, 0)) for v in (.25, .5, .75)
                      for c, half in [(start + (tip - start) * v, wide * np.interp(v, ALONG, LEAF) / 2)]]


class Found:
    """The locks of a known hair (hair_trace.Known): `locks` as hair_strands.built() gives them, `parts` all of them as
    one closed skin. seen: what clear() gives."""
    free, band, worn = [], None, None

    def __init__(self, H, seen, colour):
        self.H, self.V, self.S, self.u = H, H.V, H.S, H.V.u
        V, S, u = self.V, self.S, self.u
        self.seen, self.colour = seen, colour
        light = np.median([s.light for k in self.seen for s in self.seen[k]] or [0])
        for s in (s for k in self.seen for s in self.seen[k]):
            s.dim = s.light < DIM[int(s.at[1] > V.iris)] * light
        for k, q in self.seen.items():      # behind the ears and in the neck the shade hides the points: they hang down
            m = V.mask[k]
            for s in q:
                if s.dim and s.at[1] > V.iris + .2 * u:
                    x, y = s.at[0] + .3 * (s.tip[0] - s.at[0]), s.at[1]
                    while y + 1 < V.R and m[int(y + 1), int(x + V.W)]:
                        y += 1
                    s.tip = np.array((x, max(y, s.tip[1])))
        self.middle = np.array([0, S.top + .45 * (V.iris - S.top), np.interp(V.iris, S.rows, S.zm)])
        self.wide = {k: self.widths(V.mask[k]) for k in V.mask}
        # Below its widest place the hair hangs, it follows the head only half of the way in
        self.hx, self.hf, self.hb = ((np.maximum.accumulate(v) + v) / 2 for v in (S.hx, S.hf, S.hb))
        # As low over the forehead as the locks cover it
        self.crown = {k: hair_lines.crown(m, V, S)[::-1] - (V.W, 0) for k, m in self.areas().items()}
        # The crown in space: aside from the front or the back, ahead from the side
        side = [self.crown[k][0] for k in ("front", "back") if k in self.crown]
        self.root = np.array([np.mean(side) if side else 0, np.mean([c[1] for c in self.crown.values()]),
                              self.crown["side"][0] if "side" in self.crown else np.interp(S.top + .4 * u, S.rows, S.zm)])
        self.used, self.locks = self.chosen(), []
        if "back" not in V.mask:
            self.crown["back"] = self.root[:2]
            self.used += [(s, False) for s in self.behind()]
        base = self.round(.5)
        for s, mirror in self.used:
            self.add(s, mirror)
        locks = shown(V, [(p, np.array(t)) for _, p, t, *_ in self.locks])["front"] > 0 if "front" in V.mask else None
        bare = V.on["front"] & ~V.mask["front"] & ~locks & (V.y < V.iris) if locks is not None else None
        for f in (0, .1, .2, .3, .4):
            if bare is None:
                break
            b = self.round(f)
            p, t = b
            if ((shown(V, [(p, np.array(three(p, t)))])["front"] > 0) & bare).sum() < .01 * u * u:
                base = b
                break
        self.locks = []
        p, f = base
        t = three(p, f)
        self.locks.append(("base", p, t, p[np.array(t), 1].mean(1) > V.iris + .1 * u, True))
        self.locks.append(("knot", *self.knot(), np.zeros(36, bool), True))
        for s, mirror in self.used:
            self.add(s, mirror)
        self.prune()
        x, t, self.dark = whole([q[:4] for q in self.locks], V.body, V.tris)
        self.parts = self.fixed = [(x, t)]

    def areas(self):
        """The pixels of every view with the number of the lock they belong to."""
        return {k: sum((s.on * (i + 1) for i, s in enumerate(q)), np.zeros(self.V.mask[k].shape, int)) for k, q in self.seen.items()}

    def objects(self):
        """As hair_trace.Flat gives them."""
        x, t = self.parts[0]
        return [(x, t, ["hair_shade" if d else "hair" for d in self.dark], None)]

    def prune(self, double=.7):
        """Leaves out the locks which show too little, and those in whose place other locks would show the same."""
        V, far, wrong = self.V, [], set()
        for i, (_, p, t, _, _, *made) in enumerate(self.locks):
            x = p[:, 0].mean() / self.u
            for k in V.mask:            # the side view stands for both sides of the head
                d = drawn(V, [(p, np.array(t))], k)[1]
                d = np.where(d > V.depth[k], d, -np.inf).ravel()[V.y.ravel() < V.chin + .3 * self.u]
                skin = (np.isfinite(d) & (V.on[k] & ~V.mask[k] & ~V.worn[k]).ravel()[V.y.ravel() < V.chin + .3 * self.u]).sum()
                if i > 1 and made != [True] and skin > max(ASTRAY * np.isfinite(d).sum(), .12 * self.u ** 2):
                    wrong.add(i)        # it lies where the picture shows bare skin
                far += [np.where(sx * x > -.3, d, -np.inf) for sx in ((1, -1) if k == "side" else (1,))]
        far = np.concatenate(far).reshape(len(self.locks), -1).astype(np.float32)
        far, left = far[:, np.isfinite(far).any(0)], [i for i in range(len(self.locks)) if i not in wrong]
        while True:
            now, worst = far[left], None
            # Double is only what another lock shows as far out: a lock that lies below it is not the same
            top, many = now.argmax(0), (now[1:] > now.max(0) - SAME * self.u).sum(0) > 1
            size = np.bincount(top, minlength=len(left)) / self.u ** 2
            rest = np.bincount(top, many, len(left)) / np.maximum(size * self.u ** 2, 1)
            bad = [(size[i], i) for i in range(1, len(left)) if size[i] < SHOWN or rest[i] > double and not self.locks[left[i]][4]]
            if not bad:
                break
            left.pop(min(bad)[1])
        self.locks = [q for i, q in enumerate(self.locks) if i in left or q[5:] == (True,)]

    def widths(self, m):
        """How far a view shows hair to either side in every row (least, most)."""
        out = np.full((len(m), 2), np.nan)
        for y in np.nonzero(m.any(1))[0]:
            x = np.nonzero(m[y])[0]
            out[y] = x[0] - self.V.W, x[-1] + 1 - self.V.W
        return out

    def limit(self, view, row, v, over):
        """v no further out than a view shows hair in a row."""
        w = self.wide.get(view)
        if w is None:
            return v
        y = int(np.clip(row, 0, len(w) - 1))
        near = w[max(y - 2, 0):y + 3]
        if np.isnan(near).all():
            return v
        return float(np.clip(v, np.nanmin(near[:, 0]) - over, np.nanmax(near[:, 1]) + over))

    # -------------------------------------------------- the base

    def line(self):
        """The row where the hair ends over the bare face, for every column of the front view: that of the nearest one
        which shows it."""
        V, u = self.V, self.u
        if "front" not in V.mask:
            return np.full(2 * V.W, float(V.iris))
        bare = opened(V.on["front"] & ~V.mask["front"] & ~V.worn["front"] & (V.y > self.S.top + .3 * u) & (np.abs(V.x) < .7 * u), .03 * u)
        at = np.nonzero(bare.any(0))[0]
        if not len(at):
            return np.full(2 * V.W, float(V.iris))
        top = np.interp(np.arange(2 * V.W), at, np.minimum(bare[:, at].argmax(0), V.iris))
        r = int(NEAR_BY * u)
        return np.min([np.roll(top, d) for d in range(-r, r + 1)], 0).astype(float)

    def round(self, free):
        """The base: points and faces. free: how far it ends above the bare face, in units."""
        V, S, u, K = self.V, self.S, self.u, self.H.skull
        line = self.line() - free * u       # from there on down it draws back into the head, in every column of the front view
        edge = float(line.min())
        k = "back" if "back" in V.mask else "side"
        low = np.nonzero(V.mask[k].sum(1) > .5 * u)[0][-1] - .2 * u
        low = min(low, V.chin + .25 * u) if len(S.rows) else low
        head = min(S.top + .5 * u, K.up.min() - (COVER + .02) * u)
        rows = np.concatenate([[head, head + .08 * u, head + .2 * u], np.linspace(head + .4 * u, low, 8)])
        rows = np.unique(np.concatenate([rows[np.abs(rows - edge) > .1 * u], [edge - .12 * u, edge]]))
        out = []
        for r in rows:
            xc, hx, zm, hf, hb = (float(np.interp(r, S.rows, a)) for a in (S.xc, S.hx, S.zm, S.hf, S.hb))
            share = np.interp((r - S.top) / u, *BASE.T)
            f, b, w = zm + hf * share, zm - hb * share, hx * share
            skull, *bald = (float(np.interp(r, S.rows, a)) for a in (K.cz, K.R[:, 180], K.R[:, 90], K.R[:, 0]))
            if bald[2] > 0 and r < V.chin:      # all round outside the bald head
                w, b = min(max(w, bald[1] + .08 * u), hx), max(min(b, skull - bald[2] - .08 * u), zm - hb)
                f = max(f, skull + bald[0] + .08 * u)
            ear = min(skull + .1 * u, f)
            t = np.clip((r - edge) / (.6 * u), 0, 1) ** 2
            back = min(f, skull + bald[0] - .15 * u) * (1 - t) + ear * t
            if r > V.iris + .5 * u:
                b = min(b, back - .2 * u)
            if r == rows[-1]:       # it closes below, under the points of the locks
                w, b = .8 * w, b + .1 * u
            out.append((r, w, max(f, b + .15 * u), b, max(back, b + .15 * u)))
        p, f = Base([q[:4] for q in out], SIDES).mesh()
        drawn = Base([(*q[:2], q[4], q[3]) for q in out], SIDES).mesh()[0]
        t = np.clip((p[:, 1] - line[np.clip(p[:, 0] + V.W, 0, len(line) - 1).astype(int)]) / (.12 * u) + 1, 0, 1)
        p += (drawn - p) * t[:, None]
        # Outside the bald head all round, but not over the bare face
        low, behind = t > 0, np.cos((np.arange(len(p)) % SIDES + .5) * 2 * np.pi / SIDES) < 0
        move = (~low | behind) & (p[:, 1] < V.chin)
        t = np.array(three(p, f))
        t = t[move[t].all(1)]
        at = np.array([(a, b, 4 - a - b) for a in range(5) for b in range(5 - a)]) / 4      # places on a triangle
        for _ in range(12):         # its faces too: a corner of the head may lie between their corners
            m = K.lift(np.einsum("ka,tax->tkx", at, p[t]), COVER * u)
            far, push = np.linalg.norm(m, axis=2), np.zeros(p.shape)
            if far.max() < .005 * u:
                break
            i = far.argmax(1)
            for j in np.argsort(far.max(1)):        # the farthest one has the last word
                near = at[i[j]] > .2
                push[t[j][near]] = m[j, i[j]]
            p += push
            for i in range(len(out) - 2, -1, -1):       # a ring stays above the next one
                a = slice(i * SIDES, (i + 1) * SIDES)
                p[a, 1] = np.minimum(p[a, 1], p[a.stop:a.stop + SIDES, 1] - .03 * u)
        return p, f

    def knot(self):
        """A ball below the crown, so that no hole is left where the locks part."""
        a, u = np.arange(6) * np.pi / 3, self.u
        c = self.root + (0, KNOT * u, 0)
        p = [c - (0, KNOT * u, 0)] + [c + KNOT * u * np.array((np.cos(h) * np.sin(t), -np.sin(h), np.cos(h) * np.cos(t)))
                                      for h in (.6, -.2, -.9) for t in a] + [c + (0, KNOT * u, 0)]
        f = [[0, 1 + j, 1 + (j + 1) % 6] for j in range(6)] + [[13 + j, 13 + (j + 1) % 6, 19] for j in range(6)]
        for i in (1, 7):
            for j in range(6):
                k = (j + 1) % 6
                f += [[i + j, i + k, i + 6 + k], [i + j, i + 6 + k, i + 6 + j]]
        p = np.array(p)
        return p, orient(f, p * (1, -1, 1))

    # -------------------------------------------------- which view tells of a lock

    def place(self, view, x, row):
        """How far a place of a view lies to the side of the shell, as a share of its width there (-1..1 on it)."""
        S = self.S
        g = lambda a: float(np.interp(row, S.rows, a))
        if view == "side":
            d = x - g(S.zm)
            return d / max(g(S.hf) if d > 0 else g(S.hb), .25 * self.u)
        return (x - g(S.xc)) / max(g(S.hx), .25 * self.u)

    def chosen(self):
        """The locks to build, each from one view: [(lock, whether it is on the other side as well)]."""
        V, S, u, out = self.V, self.S, self.u, []
        def top(s):
            way = s.tip - np.mean(s.rings[0], 0)
            return s.tip[1] < S.top + .2 * u and -way[1] > .6 * abs(way[0])
        for k, locks in self.seen.items():
            for s in locks:
                if np.linalg.norm(s.tip - self.crown[k]) < np.linalg.norm(s.at - self.crown[k]):
                    continue            # it points to the crown
                if s.wide > 1.3 * s.long or s.dim and s.size < .1 * u * u or self.alone(k, s):
                    continue            # no lock, a scrap in the shade, or the hollow of an ear
                at, tip = self.place(k, *s.at), self.place(k, *s.tip)
                s.up = top(s)
                if s.up:
                    keep = k == "front" or "front" not in self.seen
                elif k == "side":
                    # One that stands out ahead on top: nothing tells how far to the side it lies
                    ahead = "front" in self.seen and tip > 1 and s.tip[1] < self.crown[k][1]
                    # In the neck the back view tells better, two sorts of points there only cross each other
                    neck = "back" in self.seen and s.dim and at < -NECK and s.tip[1] > V.iris
                    keep = at < MEET and (at > -MEET or tip < -1.1) and not ahead and not neck
                else:
                    keep = abs(at) < MEET + .06
                    # What stands out on the side which the side view does not show
                    if not keep and at < 0 and abs(tip) > 1:
                        keep = True
                if keep:
                    out.append(s)
        # What the front and the back both see beside the head or on top lies in the middle of it
        for s in out:
            s.mid = 1.
        for s in [s for s in out if s.view == "back"]:
            for q in out:
                if q.view == "front" and np.hypot(*(q.tip - s.tip)) < .2 * u and abs(self.place("back", *s.tip)) > 1:
                    q.mid = .35 if s.tip[1] < S.top + .35 * u else 1.
                    out.remove(s)
                    break
        # A lock beside the head is seen from the front as well when it stands out there: that tells how far
        for s in out:
            s.far = [self.stands(s, sx) for sx in (1, -1)] if s.view == "side" else None
        told = [q for s in out if s.far for _, q in s.far if q is not None and abs(self.place(q.view, *q.at)) > FLAT]
        out = [s for s in out if not any(s is q for q in told)]
        return [(s, s.view == "side" and not s.up) for s in out]

    def behind(self):
        """Locks for the back of the head when no picture shows it: two layers of them round the middle, as wide as those
        of the side view, down to where the side view shows points at the back."""
        S, u, V = self.S, self.u, self.V
        side = [s for s in self.seen.get("side", []) if self.place("side", *s.at) < 0]
        lit = [s.light for k in self.seen for s in self.seen[k] if not s.dim]
        low = np.nonzero(V.mask["side"][:, :int(V.W + np.interp(V.iris, S.rows, S.zm))].any(1))[0][-1] if "side" in V.mask else V.chin
        wide = float(np.clip(np.median([s.wide for s in side]) if side else .5 * u, .4 * u, .6 * u))
        out, g = [], lambda a, row: float(np.interp(row, S.rows, a))
        for dim, end in ((True, low), (False, S.top + .66 * (low - S.top))):
            half = .8 * g(self.hx, end)
            n = max(3, int(round(2 * half / (.85 * wide)))) + (0 if dim else 1)
            for i in range(n):
                share = 2 * i / (n - 1) - 1
                tip = np.array((g(S.xc, end) + share * half, end - (.02 if i % 2 else .18) * u))
                start = np.array((g(S.xc, end) + share * half * .5, V.iris - .5 * u)) if dim else self.crown["back"] + (share * .4 * u, .3 * u)
                out.append(Made(start, tip, wide, dim, np.median(lit) if lit else 0))
        return out

    def alone(self, view, s, most=.6):
        """Whether an area lies in the middle of bare skin."""
        V, on = self.V, s.on
        rim = ~on & (away(~on, 4) < 3)
        return (rim & V.on[view] & ~V.mask[view]).sum() > most * rim.sum()

    def stands(self, s, sx):
        """How far to one side the point of a lock of the side view stands out in the others: (x, the lock there)."""
        near = [(abs(q.tip[1] - s.tip[1]), i, q) for i, q in enumerate(self.seen.get("front", []) + self.seen.get("back", []))
                if q.tip[0] * sx > 0 and abs(self.place(q.view, *q.tip)) > 1.02 and abs(q.tip[1] - s.tip[1]) < .12 * self.u]
        if s.up or not near:
            return None, None
        q = min(near, key=lambda n: n[:2])[2]
        return float(q.tip[0]), q

    # -------------------------------------------------- the body of a lock

    def deep(self, view, x, row, share, mid=1., flat=FLAT):
        """The other coordinate of a place, on the shell drawn in by a share. mid: less than 1 for what lies nearer to
        the middle; flat: places further out lie no deeper than there."""
        S = self.S
        g = lambda a: float(np.interp(row, S.rows, a))
        q = np.clip(self.place(view, x, row) / share, -flat, flat)
        far = (1 - abs(q) ** ROUND) ** (1 / ROUND) * share * mid
        if view == "side":
            return g(S.xc) + g(self.hx) * far
        return g(S.zm) + (g(self.hf) * far if view == "front" else -g(self.hb) * far)

    def spot(self, view, p, share, mid=1., flat=FLAT):
        d = self.deep(view, *p, share, mid, flat)
        if view == "side":
            d = min(self.limit(k, p[1], d, 0) for k in ("front", "back") if k in self.wide)
            return np.array((d, p[1], p[0]))
        return np.array((p[0], p[1], self.limit("side", p[1], d, 0)))

    def way(self, s):
        """A lock evened out: [(its two edges, how far along it from the crown)]. It sets out from the crown, or from
        where it comes out from below the others when it lies in the shade, and bends one way only."""
        u, c = self.u, np.array([(a + b) / 2 for a, b in s.rings])
        start = self.crown[s.view]
        if s.up:
            start = start + (0, .3 * u)
        elif s.dim:
            d = c[0] - (c[1] if len(c) > 1 else s.tip)
            start = c[0] + d / max(np.linalg.norm(d), 1e-9) * .3 * u
        # A smooth curve through the middle of what is seen of it: one bend, and a second one where the pixels ask for it
        chain = np.concatenate([[start], c, [s.tip]])
        t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1))])
        t = t[1:-1] / t[-1]
        k = np.stack([3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t)], 1)
        rest = c - np.outer((1 - t) ** 3, start) - np.outer(t ** 3, s.tip)
        # For one bend alone the two handles h satisfy 3 h1 - start = 3 h2 - tip
        k, rest = np.concatenate([k, [[STIFF, -STIFF]]]), np.concatenate([rest, [STIFF * (start - s.tip) / 3]])
        h = np.linalg.lstsq(k, rest, rcond=None)[0]
        at = lambda v: (1 - v) ** 3 * start + 3 * v * (1 - v) ** 2 * h[0] + 3 * v ** 2 * (1 - v) * h[1] + v ** 3 * s.tip
        long = sum(np.linalg.norm(at(v + .05) - at(v)) for v in np.arange(0, 1, .05))
        # As wide as its area is, evened out: a leaf, and halfway from it to what every ring measures
        seen = np.array([np.linalg.norm(b - a) for a, b in s.rings])
        wide = np.median(seen / np.maximum(np.interp(t, ALONG, LEAF), .3))
        wide = float(np.clip(wide * 1.1 + 2 * EDGE * u, .22 * u, WIDEST * u))
        room = lambda v: np.interp(v, np.r_[0, t, 1], np.r_[.6 * seen[0], seen, 0]) * 1.1 + 2 * EDGE * u
        out = []
        for v in np.linspace(.15, .93, int(np.clip(round(long / (.3 * u)), 3, 6))):
            d = at(v + .03) - at(v - .03)
            d /= max(np.linalg.norm(d), 1e-9)
            half = np.array((-d[1], d[0])) * (wide * np.interp(v, ALONG, LEAF) + min(room(v), WIDEST * u)) / 4
            out.append(((at(v) + half, at(v) - half), v))
        return out

    def add(self, s, mirror):
        u, view = self.u, s.view
        axis, spots, thick, ring = np.array(AXIS[view]), [], [], self.way(s)
        flat = FLAT if s.up or abs(self.place(view, *s.tip)) > 1.05 else NEAR       # it stands out, or goes round the head
        for (a, b), v in ring:
            share = np.interp(v, ALONG, OUT) if not s.dim else .8 + .15 * v
            spots.append([self.spot(view, e, share, s.mid, flat) for e in (a, b)])
            much = THICK if not s.dim else THICK / 2        # smooth in the shade
            thick.append(float(np.clip(much * np.linalg.norm(b - a), .05 * u, .17 * u)))
        spots.append([self.spot(view, s.tip, OUT[-1], s.mid, flat)])
        if s.up:                # a lock that stands up: as deep as the side view shows it
            z = self.tops(s)
            for q, t in zip(spots, np.linspace(0, 1, len(spots))):
                for e in q:
                    e[2] = self.root[2] * (1 - t) + z[1] * t
            thick = [max(v, .5 * z[2] * (1 - .6 * i / len(thick))) for i, v in enumerate(thick)]
        for sx in ((1, -1) if mirror else (1,)):
            q = [[e.copy() for e in both] for both in spots]
            if not s.up and not s.dim:      # all of them meet in the crown
                deep = 0 if view == "side" else 2
                for both, (_, v) in zip(q, ring):
                    for e in both:
                        e[deep] += (self.root[deep] * (sx if deep == 0 else 1) - e[deep]) * max(1 - v / .4, 0)
            if not s.up:
                self.outside(q)
            if s.far and s.far[0 if sx > 0 else 1][0] is not None:      # the last part of it bends out to there
                far = abs(s.far[0 if sx > 0 else 1][0])
                q[-2] = [e + (max((far - e[0]) * .3, 0), 0, 0) for e in q[-2]]
                q[-1][0][0] = max(far, q[-1][0][0])
            got = self.sound(q, thick, axis, 1. if s.up else SINK, [float(KEEL * np.clip((.8 - v) / .4, 0, 1)) for _, v in ring])
            if got is None:
                continue
            p, t = got
            # The darker colour is for what hangs over, not for the sides of what lies on the head
            over = np.linalg.norm(p[np.array(t)].mean(1) - q[-1][0], axis=1) < .5 * np.linalg.norm(p[0] - q[-1][0])
            dark = np.ones(len(t), bool) if s.dim else under(p, t) & over
            if sx < 0:
                p, t = p * (-1, 1, 1), [e[::-1] for e in t]
            self.locks.append((f"{view}_{len(self.locks)}", p, t, dark, abs(self.place(view, *s.tip)) > 1.1,
                               isinstance(s, Made)))

    def outside(self, spots):
        """Moves the edges of a lock outside the bald head, halfway between two rings as well."""
        lift = lambda e: self.H.skull.lift(e[None], (COVER + .03) * self.u)[0]
        for _ in range(3):
            for e in (e for q in spots for e in q):
                e += lift(e)
            for q, n in zip(spots, spots[1:]):
                for i, e in enumerate(q):
                    m = lift((e + n[i % len(n)]) / 2)
                    e += m
                    n[i % len(n)] += m / (3 - len(n))

    def sound(self, spots, thick, axis, sink, keel):
        """The body of a lock, without the rings that would make it run through itself; None if it always does."""
        n = len(thick)
        fewer = [()] + [(i,) for i in range(1, n)] + [(i, j) for i in range(1, n) for j in range(i + 1, n)] + [tuple(range(1, n))]
        for much, reach in ((1, 1), (1, 0), (.5, 0)):
            for gone in fewer:
                keep = [i for i in range(n + 1) if i not in gone]
                p, f = body([spots[i] for i in keep], [thick[i] * much for i in keep[:-1]], axis, self.middle, sink,
                            [keel[i] * reach for i in keep[:-1]])
                t = three(p, f)
                if not tangled(p, t):
                    return p, t
        return None

    def tops(self, s):
        """How far ahead a lock on the top starts and ends."""
        S, u = self.S, self.u
        near = [q for q in self.seen.get("side", []) if abs(q.tip[1] - s.tip[1]) < .3 * u and q.up]
        if near:
            q = min(near, key=lambda q: abs(q.tip[1] - s.tip[1]))
            return float(np.mean([e[0] for e in q.rings[0]])), float(q.tip[0]), q.wide
        z = float(np.interp(S.top + .3 * u, S.rows, S.zm))
        return z, z, 0
