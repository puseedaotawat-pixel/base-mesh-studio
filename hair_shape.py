"""The hair of the head in space: the net's facets tilted until they are as light and dark as the picture's, the
locks standing out from each other in steps, nothing of the head coming through, the outline on the picture's.
"""
import numpy as np

from hair_fit import across, at_edge, drawn, edge_of, fitted, moves, outward, pairs
from hair_pixels import away, bilinear, grown, nearest_surface, signed
from hair_plane import fans
from hair_tint import LUMA
from hair_views import ROUND
from sheet import closed, opened, soft

# Places on a facet where it is asked
SEVEN = np.array([(1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6), (.44, .44, .12), (.12, .44, .44),
                  (.44, .12, .44)])
THIRTEEN = np.array([(1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6), (.46, .46, .08),
                     (.08, .46, .46), (.46, .08, .46), (.8, .1, .1), (.1, .8, .1), (.1, .1, .8), (1, 0, 0), (0, 1, 0),
                     (0, 0, 1)])
USUAL = np.array([0, 0, -.55, .4])          # the light of a picture that tells little: from above, a bit from ahead


def cross(a, b):
    """The cross product of pairs of numbers."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def eye(n, k):
    """Directions as the camera of a view has them: across, down, towards it."""
    if k == "side":
        return np.stack([n[..., 2], n[..., 1], np.abs(n[..., 0])], -1)
    return n * {"front": (1, 1, 1), "back": (-1, 1, -1)}[k]


def fitting(E, y, w, start, tie, turns=6):
    """The light in which surfaces that look in the directions E (as a view has them) are as light as y, odd ones
    left out; w: how much each counts; start: the light to stay near to, and tie: how near. A light is a lightness
    of its own (a logarithm), and what each direction adds to it: across, down, towards the eye."""
    A, g = np.concatenate([np.ones((len(E), 1)), E], 1), w
    hold = np.diag([.1 * tie, tie, tie, tie]) * max(w.sum(), 1e-9)
    for _ in range(turns):
        c = np.linalg.solve((A * g[:, None]).T @ A + hold, (A * g[:, None]).T @ y + hold @ start)
        g = w / (1 + ((y - A @ c) / .22) ** 2)
    return c


def lights(Q):
    """The light of every view of the pictures, as the smooth surface tells it, and the usual lightness that all is
    measured from."""
    C, names = Q.C, list(Q.C.V.mask)
    sees = np.stack([C.view[k][0] for k in names])
    best, surely = sees.argmax(0), sees.max(0)
    Y, use, N = np.log(np.maximum(Q.c @ LUMA, 1e-4)), Q.mask & (surely > .35), np.zeros((*Q.mask.shape, 3))
    for i, k in enumerate(names):
        N[best == i] = eye(C.n[best == i], k)
    usual = np.median(Y[use])
    y = np.clip(Y - usual, -1.2, .8)
    c = fitting(N[use], y[use], np.ones(use.sum()), USUAL, .12)
    if np.linalg.norm(c[1:]) < .6:          # a picture with hardly any light in it
        c[1:] *= .6 / max(np.linalg.norm(c[1:]), 1e-9)
    each = [use & (best == i) for i in range(len(names))]
    return np.array([fitting(N[m], y[m], np.ones(m.sum()), c, .12) for m in each]), usual


class Sight:
    """For the points `old` of a net: the view `best` that sees each best, how `sure`ly, and the `way` it goes when it
    stands out: towards that view's eye, so that it stays where the view has it; on top of the head, that none sees
    well, off the head."""
    def __init__(self, Q, old, least=.45):
        self.V, at, n = Q.C.V, Q.q[old], Q.n[old]
        self.names, self.home = list(Q.C.V.mask), Q.C.at(at)
        face = np.stack([bilinear(Q.C.view[k][0], *at.T) for k in self.names])
        self.best, self.sure = face.argmax(0), face.max(0) > least
        d = np.zeros((len(self.names), len(old), 3))
        for i, k in enumerate(self.names):
            d[i] = np.sign(n[:, :1]) * (1, 0, 0) if k == "side" else (0, 0, 1. if k == "front" else -1.)
        free = .25 * n + (face[:, :, None] ** 3 * d).sum(0)
        own = d[self.best, np.arange(len(old))]
        self.way = np.where(self.sure[:, None], own, free / np.linalg.norm(free, axis=1, keepdims=True))

    def kept(self, x):
        """The points where the view that sees them best has them; how near they are to it stays."""
        x, m = x.copy(), len(self.best)
        for i, k in enumerate(self.names):
            on = np.nonzero(self.sure & (self.best == i))[0]
            for a in (1, 2 if k == "side" else 0):
                x[on, a] = self.home[on, a]
        return x

    def snap(self, Q, tol=.025, reach=.22, tips=.32):
        """The points of the net's rim put on the outline of the view that sees them best: its corners each take the
        nearest one. Lengths in units, see hair_fit.fitted."""
        V, u, home, t = self.V, Q.u, self.home.copy(), Q.t
        for i, k in enumerate(self.names):
            on = Q.edge[self.sure[Q.edge] & (self.best[Q.edge] == i)]
            if len(on):
                lines, worn = edge_of(V, k, tol, True)
                axis = [2 if k == "side" else 0, 1]
                p = home[on][:, axis]
                move, _ = moves(V, k, p, lines, worn, reach, tips, np.zeros(len(on), bool))
                home[on[:, None], axis] = p + move
        # No triangle turns over in the view that sees all of it best
        step, view = np.ones(len(home)), np.where(self.sure, self.best, -1)[t]
        for i, k in enumerate(self.names):
            own, axis = t[(view == i).all(1)], [2 if k == "side" else 0, 1]
            area = lambda x: cross(x[own[:, 1]][:, axis] - x[own[:, 0]][:, axis], x[own[:, 2]][:, axis] - x[own[:, 0]][:, axis])
            a = area(self.home)
            for _ in range(6):
                bad = area(self.home + (home - self.home) * step[:, None]) * np.sign(a) < .15 * np.abs(a)
                if not bad.any():
                    break
                step[np.unique(own[bad])] *= .6
        self.home = self.home + (home - self.home) * step[:, None]

    def inside(self, x, by=.02, most=.4):
        """The points moved along their way, no farther than they have to, until no other view sees them outside the
        hair."""
        V, u, W = self.V, self.V.u, self.V.W
        edge = {k: signed(closed(V.may(k), .05 * u) | V.mask[k], .5 * u) for k in V.mask}

        def out(y):
            """How far points lie outside, in pixels, in the view that has them farthest outside."""
            far = np.zeros(len(y))
            for i, (k, f) in enumerate(edge.items()):
                side, sign = k == "side", 1 if k == "front" else -1
                row, col = place(V, k, y)
                deep = V.depth[k][np.clip(y[:, 1].astype(int), 0, V.R - 1), np.clip((col + .5).astype(int), 0, 2 * W - 1)]
                near = np.abs(y[:, 0]) if side else y[:, 2] * sign
                on = (near > deep - .04 * u) & (side | (near > (V.q["ear_z"] - .2 * u) * sign)) & ~(self.sure & (self.best == i))
                far = np.maximum(far, np.where(on, -bilinear(f, row, col), 0))
            return far

        now = out(x)
        best, to = np.where(now > by * u, now, 0), x.copy()
        for f in np.arange(.02, most, .02):
            for s in (-f, f):
                todo = best > by * u
                if not todo.any():
                    return to
                y = x + self.way * s * u
                d = out(y)
                better = todo & (d < best - .01 * u)
                to[better], best[better] = y[better], np.where(d <= by * u, 0, d)[better]
        return to

    def clear(self, K, x, t, by, ease=None):
        """The points pushed out of the bald head K towards the eye, and the facets between them. ease: see `cover`."""
        u, x = K.u, self.kept(x)
        for _ in range(3):
            for f in np.arange(.02, .5, .02):
                inside = np.linalg.norm(K.lift(x, by * u), axis=1) > 1e-6 * u
                if not inside.any():
                    break
                x[inside] += self.way[inside] * .02 * u
            x = self.kept(cover(K, x, t, by, ease=ease))
        return x


def bounds(H, x, way, most, by=.02, step=.02):
    """How far points can go back (as a number below 0) until they come `by` near the head, and forth along `way`
    until they leave the hair of a view; no further than `most`; in units."""
    V, u, K, far = H.V, H.u, H.skull, np.arange(step, most + step / 2, step)
    back, forth_ = np.full(len(x), -most), np.full(len(x), most)
    for f in far[::-1]:
        back[np.linalg.norm(K.lift(x - way * f * u, by * u), axis=1) > 0] = -f + step
    inside = {k: signed(closed(V.may(k), .05 * u) | V.mask[k], .5 * u) for k in V.mask}
    now = {k: bilinear(m, *place(V, k, x)) for k, m in inside.items()}
    for f in far[::-1]:
        y = x + way * f * u
        for k, m in inside.items():
            d = bilinear(m, *place(V, k, y))
            forth_[(d < -by * u) & (d < now[k] - .3 * step * u)] = f - step
    return back, forth_


def place(V, k, x):
    """The row and column of points in a view, to look something up there."""
    return x[:, 1] - .5, x[:, 2 if k == "side" else 0] + V.W - .5


def relief(H, Q, P, x0, still, known, most=.25, hold=.05, firm=.3, plane=.2, dim=.35, turns=16):
    """The points x0 of the layers P of a net moved back or forth until its facets are as light and as dark as the
    picture where they lie, in the light the picture has; those that look alike side by side lie in one plane, and
    the upper side of a ledge stands out over the lower one. still: the points that make the outline; known: how sure
    the place of a point is otherwise (0 to 1); most: how far one may go, in units; hold: how hard it is to go that
    far, and firm: for those of the outline; plane: how much an even plane counts; dim: and how much what lies in the
    shadow beside a ledge."""
    C, u, t, m = Q.C, Q.u, P.t[:len(Q.t)], len(P.old)
    L, usual = lights(Q)
    v, names = Q.q[Q.t], list(C.V.mask)
    goal = np.clip(np.median(Q.light[Q.pixels(v, x0[t] / u, SEVEN)], 1) - usual, -1.2, .8)
    at = np.clip(v.mean(1).round().astype(int), 0, np.array(Q.mask.shape) - 1)
    faces = Q.face[:-1, at[:, 0], at[:, 1]]
    view, weight = faces.argmax(0), np.clip(faces.max(0), 0, 1)
    weight[P.shaded] *= dim
    way, sign = P.sight.way, np.sign((outward(Q.x, Q.t)[0] * Q.n[Q.t].mean(1)).sum(1).sum())

    def turned(g):
        """Directions as the view has them that sees the facet best."""
        out = np.zeros_like(g)
        for i, k in enumerate(names):
            out[view == i] = eye(g[view == i], k)
        return out

    tone = lambda g: L[view, 0] + (turned(g) * L[view, 1:]).sum(1)
    g0, a0 = outward(Q.x, Q.t)
    g0, weight = g0 * sign, weight * np.sqrt(np.sqrt(a0 / a0.mean()))
    lo, hi = bounds(H, x0, way, most)
    tie = np.maximum(np.where(still, firm, hold), 1.5 * known) ** 2 * 100
    low = np.nonzero(P.over != np.arange(m))[0]
    top, n = P.over[low], Q.n[P.old[low]]
    apart, lean = ((x0[top] - x0[low]) * n).sum(1) / u, ((way[top] * n).sum(1), (way[low] * n).sum(1))
    # Neighbours, and how much alike the picture shows them
    a, b, one, other = pairs(t)
    long = np.linalg.norm(x0[a] - x0[b], axis=1)
    alike = np.sqrt(plane * long / long.mean() * np.exp(-((goal[one] - goal[other]) / .12) ** 2))[:, None]
    d, eps, far = np.zeros(m), 1e-3, lambda d: x0 + way * d[:, None] * u
    for turn_ in range(turns):
        x = far(d)
        f = outward(x, t)[0] * sign
        if turn_ and turn_ % 4 == 0:        # the facets know the light better than the smooth surface did
            E, w = turned(f), weight ** 2 * np.sqrt(a0 / a0.mean())
            L = np.array([fitting(E[view == i], goal[view == i], w[view == i], c, .05) for i, c in enumerate(L)])
        now, J, B = tone(f), np.zeros((len(t), m)), np.zeros((len(t), m, 3))
        for j in range(3):
            p = x[t].copy()
            p[:, j] += way[t[:, j]] * eps * u
            e = -np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) * sign
            e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
            J[np.arange(len(t)), t[:, j]] += weight * (tone(e) - now) / eps
            B[np.arange(len(t)), t[:, j]] += (e - f) / eps
        B, turn = (B[one] - B[other]) * alike[:, None], (f[one] - f[other]) * alike
        short = np.maximum(P.gap[low] - apart - d[top] * lean[0] + d[low] * lean[1], 0) * 12
        G, i = np.zeros((len(low), m)), np.arange(len(low))
        G[i, low] += 12 * (short > 0) * lean[1]
        G[i, top] -= 12 * (short > 0) * lean[0]
        J = np.concatenate([J, B.transpose(0, 2, 1).reshape(-1, m), G])
        r, new, go = np.concatenate([weight * (now - goal), turn.ravel(), short]), d, np.ones(m, bool)
        for _ in range(4):                  # those that would leave their bounds stay there
            q = J[:, go]
            step = np.zeros(m)
            step[go] = np.linalg.solve(q.T @ q + np.diag(tie[go]), -(q.T @ r + (tie * d)[go]))
            new = np.clip(d + np.clip(step, -.05, .05), lo, hi)
            stuck = go & (((d <= lo + 1e-6) & (step < 0)) | ((d >= hi - 1e-6) & (step > 0)))
            if not stuck.any() or stuck.sum() == go.sum():
                break
            go &= ~stuck
        for _ in range(4):                  # no facet turns far away from where the surface looks
            bad = ((outward(far(new), t)[0] * sign * g0).sum(1) < .5) & (a0 > 1e-4 * u * u)
            if not bad.any():
                break
            w = np.unique(t[bad])
            new[w] = (new[w] + d[w]) / 2
        d = new
    return far(d)


def overlap(V, parts):
    """Which share of the pixels of a hair are the right ones, over all views."""
    first = np.cumsum([0] + [len(x) for x, _ in parts])
    x, t = np.concatenate([x for x, _ in parts]), np.concatenate([t + k for (_, t), k in zip(parts, first)])
    out = []
    for k, m in V.mask.items():
        on = nearest_surface(*across(V, k, x), t, m.shape) > V.depth[k]
        hair = on & ~(V.unsure[k] & ~m)
        out.append((hair & m).sum() / max((hair | m).sum(), 1))
    return float(np.mean(out))


def likeness(V, T, parts):
    """How much a hair looks like the picture's, to choose between two: which share of its pixels are the right
    ones, and how much of the light and dark in the picture its facets explain."""
    first = np.cumsum([0] + [len(x) for x, _ in parts])
    x, t = np.concatenate([x for x, _ in parts]), np.concatenate([t + k for (_, t), k in zip(parts, first)])
    n, right, A, y = outward(x, t)[0], [], [], []
    for k, m in V.mask.items():
        d, who = nearest_surface(*across(V, k, x), t, m.shape, which=True)
        on = d > V.depth[k]
        hair, see = on & ~(V.unsure[k] & ~m), on & V.plain[k]
        right.append((hair & m).sum() / max((hair | m).sum(), 1))
        A.append(np.concatenate([np.ones((see.sum(), 1)), eye(n[who[see]], k)], 1))
        y.append(soft(np.log(np.maximum(T.pic[k] @ LUMA, 1e-4)), .02 * V.u)[see])
    A, y = np.concatenate(A), np.concatenate(y)
    rest = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return float(np.mean(right) + .3 * (1 - rest.var() / max(y.var(), 1e-9)))


def cover(K, x, t, by=.03, turns=12, ease=None):
    """Points pushed out where a facet between them cuts into the bald head K, those near the place the most. ease:
    how easily each point moves (1, or less)."""
    x, ease = x.copy(), np.ones(len(x)) if ease is None else ease
    for _ in range(turns):
        m = K.lift(np.einsum("bc,fcd->fbd", THIRTEEN, x[t]), by * K.u)
        l = np.linalg.norm(m, axis=-1)
        if l.max() < 1e-6:
            break
        j, push, most = l.argmax(1), np.zeros((len(x), 3)), np.zeros(len(x))
        for i in np.nonzero(l.max(1) > 1e-6)[0]:
            share, w = THIRTEEN[j[i]], ease[t[i]]
            for v, s in zip(t[i], share * w / (share ** 2 * w).sum()):
                if l[i, j[i]] * s > most[v]:
                    most[v], push[v] = l[i, j[i]] * s, m[i, j[i]] * s
        x += push * 1.05
    return x


def poked(K, x, t, by=.025, turns=12, ease=None):
    """Facets pushed out where a corner or an edge of the head comes through them, seen from the middle of the
    head. ease: see `cover`."""
    V, u, p, x, ease = K.V, K.u, K.V.body, x.copy(), np.ones(len(x)) if ease is None else ease
    q = V.bald[p[V.bald][:, :, 1].max(1) < V.chin + .2 * u]
    e = np.unique(np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 0]]]), 1), axis=0)
    middle = np.array([0, V.iris - .1 * u, float(np.interp(V.iris, K.S.rows, K.cz))])
    d = np.concatenate([p[np.unique(q)]] + [p[e[:, 0]] * (1 - f) + p[e[:, 1]] * f for f in (.17, .33, .5, .67, .83)]
                       + [p[q].mean(1)]) - middle
    r = np.linalg.norm(d, axis=1)
    d /= r[:, None]
    for _ in range(turns):
        a = x[t] - middle
        n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
        down = d @ n.T
        s = np.where(np.abs(down) > 1e-9, (n * a[:, 0]).sum(1) / np.where(np.abs(down) > 1e-9, down, 1), -1)
        w = np.stack([np.einsum("ij,fj->if", d, np.cross(a[:, (i + 1) % 3], a[:, (i + 2) % 3])) for i in range(3)], -1)
        through = (np.sign(w) >= 0).all(-1) | (np.sign(w) <= 0).all(-1)
        i, f = np.nonzero(through & (s > .3 * r[:, None]) & (s < r[:, None] + by * u))
        if not len(i):
            break
        push, most = np.zeros((len(x), 3)), np.zeros(len(x))
        b = np.abs(w[i, f])
        b /= np.maximum(b.sum(1, keepdims=True), 1e-12)
        need = r[i] + by * u - s[i, f]
        for j in np.argsort(need):
            w = ease[t[f[j]]]
            g = need[j] / max((b[j] ** 2 * w).sum(), .34 * w.max())
            for v, k in zip(t[f[j]], b[j] * w):
                if g * k > most[v]:
                    most[v], push[v] = g * k, d[i[j]] * g * k
        x += push
    return x


def heights(Q, lines):
    """How far the points of the lines between locks stand out: tips (1) more than the corners between them (-1)."""
    at, out, middle = {}, {}, Q.x[Q.t].mean(1)
    for a, b, f, _ in lines:
        at.setdefault(a, []).append((b, f))
        at.setdefault(b, []).append((a, f))
    for v, es in at.items():
        if len(es) == 2:
            d = [Q.x[w] - Q.x[v] for w, _ in es]
            d = [e / max(np.linalg.norm(e), 1e-9) for e in d]
            bend = np.clip((np.pi - np.arccos(np.clip(d[0] @ d[1], -1, 1))) / 1.2, 0, 1)
            into = middle[[f for _, f in es]].mean(0) - Q.x[v]
            out[v] = float(bend) * (1 if (d[0] + d[1]) @ into > 0 else -1)
    return out


class Layers:
    """A net cut along its ledges: `t` its triangles, then narrow strips that close the gap between both sides of a
    ledge; for every point `old`, the point of the net it comes from, `side`, how far on top (1) or below (-1) it
    lies at a ledge, `over`, the point right above it (or itself), `high`, how far it stands out to begin with, and
    `gap`, how far it lies below the one above at least, both in units; `x`: the points before they stand out;
    `shaded`: the triangles below a ledge."""
    def __init__(self, Q, lines, tips, high=.09, deep=.05, reach=.06, gap=.1):
        self.Q, n = Q, len(Q.x)
        self.t, old, side, over, aside = Q.t.copy(), list(range(n)), [0.] * n, list(range(n)), np.zeros((n, 3))
        cut, of = {(min(a, b), max(a, b)) for a, b, _, _ in lines}, {}
        for a, b, f, g in lines:
            of.setdefault(a, []).append((f, g))
            of.setdefault(b, []).append((f, g))
        at, middle, rim, self.copy = fans(Q.t, n), Q.x[Q.t].mean(1), set(Q.edge.tolist()), {}
        for v, es in of.items():
            part, k = self.parts(v, at[v], cut)
            under = {(part[f], part[g]) for f, g in es if part[f] != part[g]}
            level = [0] * k
            for _ in range(k):
                for a, b in under:
                    level[b] = max(level[b], level[a] + 1)
            if v in rim or not under or max(level) >= k:
                continue
            number = {}
            for i in np.argsort(level, kind="stable").tolist():
                number[i] = len(old) if number else v
                if number[i] != v:
                    old.append(v)
                    side.append(0.)
                    over.append(number[i])
                side[number[i]] = 1 - 2 * level[i] / max(level)
                above = [a for a, b in under if b == i]
                if above:
                    over[number[i]] = number[max(above, key=lambda a: level[a])]
            for j, i in part.items():
                self.copy[v, j] = number[i]
                self.t[j][Q.t[j] == v] = number[i]
            d = middle[[g for _, g in es]].mean(0) - Q.x[v]
            d -= Q.n[v] * (d @ Q.n[v])
            aside[v] = d / max(np.linalg.norm(d), 1e-9) * reach * Q.u
        self.old, self.side, self.over = np.array(old), np.array(side), np.array(over)
        self.sight = Sight(Q, self.old)
        tip = np.array([tips.get(v, 0) for v in old])
        self.high = np.where(self.side > 0, high + .09 * np.maximum(tip, 0) + .05 * np.minimum(tip, 0),
                             np.where(self.side < 0, -deep, 0))
        self.gap = gap * (1 + .6 * np.maximum(tip, 0))
        self.x = Q.x[self.old]
        self.x[:n] += aside
        self.shaded = np.unique([g for _, _, _, g in lines]).astype(int)
        self.t = np.concatenate([self.t, np.array(self.strips(lines), int).reshape(-1, 3)])

    def parts(self, v, near, cut):
        """The triangles at a point, numbered by the part they are in that the ledges cut out; how many there are."""
        tri, part, k = {j: set(self.Q.t[j].tolist()) for j in near}, {}, 0
        for first in near:
            if first in part:
                continue
            part[first], todo = k, [first]
            while todo:
                s = tri[todo.pop()]
                for j in near:
                    w = (s & tri[j]) - {v}
                    if j not in part and w and (min(v, *w), max(v, *w)) not in cut:
                        part[j] = k
                        todo.append(j)
            k += 1
        return part, k

    def strips(self, lines):
        """What closes the gaps: along every ledge, and at the points where more than two sides meet."""
        out, posts, at = [], {}, lambda v, j: self.copy.get((v, j), v)
        for a, b, f, g in lines:
            tri = self.Q.t[f].tolist()
            if tri[(tri.index(a) + 1) % 3] != b:            # the upper triangle runs from a to b
                a, b = b, a
            a1, b1, a2, b2 = at(a, f), at(b, f), at(a, g), at(b, g)
            out += [(b1, a1, a2)] * (a1 != a2) + [(b1, a2, b2)] * (b1 != b2)
            for v, p, q in ((a, a1, a2), (b, b2, b1)):
                if p != q:
                    posts.setdefault(v, []).append((p, q))
        for es in posts.values():
            es = [e for e in es if e[::-1] not in es]
            back = {q: p for p, q in es}
            while back:
                ring = [next(iter(back))]
                while (p := back.pop(ring[-1], None)) is not None and p != ring[0]:
                    ring.append(p)
                out += [(ring[0], ring[i], ring[i + 1]) for i in range(1, len(ring) - 1)]
        return out


def behind(H, P, Q, lines, near=.12, gap=.05):
    """How far back the points of the layers P of a net lie by the side view: every layer of locks has its own piece of
    the head's outline there, from the end of the one above it to its own. For every point its place ahead, and how
    much that is worth: 0 where the side view does not tell, and beside the head."""
    V, S, u, C, W = H.V, H.S, H.u, Q.C, H.V.W
    q, middle = Q.q[P.old], np.array(Q.mask.shape) / 2
    way = q - middle
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    a, b = (np.array([Q.q[e[i]] for e in lines]).reshape(-1, 2) for i in (0, 1))

    def above(p):
        """How many ledges lie between the crown and places of the chart."""
        d, e = (p - middle)[:, None], (b - a)[None]
        s = cross(d, e)
        s = np.where(np.abs(s) > 1e-9, s, 1e-9)
        f, g = cross(a[None] - middle, e) / s, cross(a[None] - middle, d) / s
        return ((f > 0) & (f < 1) & (g >= 0) & (g < 1)).sum(1)

    # The back of the head in the side view, row by row, where nothing hides it
    m, rows = V.mask["side"] & ~H.P.tail["side"], np.arange(V.R)
    first = np.where(m.any(1), m.argmax(1), 0)
    other = H.P.tail["side"] | V.worn["side"] | V.cover["side"] | opened(V.on["side"] & ~V.mask["side"], .04 * u)
    free = m.any(1) & ~np.array([other[r, max(c - int(near * u), 0):c].any() for r, c in enumerate(first)])
    free &= np.abs(first - W - np.interp(rows, S.rows, S.zm - S.hb)) < .4 * u
    # The lowest place of every ledge near the middle of the back
    r, turns = np.arange(4, min(Q.mask.shape) / 2 - 2), np.linspace(-.75, .75, 61)
    line = middle + r[None, :, None] * np.stack([-np.cos(turns), np.sin(turns)], -1)[:, None]
    i, j = np.clip(line.round().astype(int), 0, np.array(Q.mask.shape) - 1).transpose(2, 0, 1)
    number, row = above(line.reshape(-1, 2)).reshape(i.shape), np.where(Q.mask[i, j], C.p[i, j, 1], -1)
    known, start = [], float(S.top)
    for v in range(number.max() + 1):
        e = float(np.where(number == v, row, -1).max())
        if v < number.max():                # the step in the outline that this end makes
            k = np.arange(int(max(e - near * u, 3)), int(min(e + near * u, V.R - gap * u - 3)))
            step = first[k + int(gap * u)] - first[k]
            e = float(k[step.argmax()]) if len(k) and step.max() > .04 * u else e
        ok = (rows >= start + (gap * u if v else 0)) & (rows <= e) & free
        known.append((rows[ok], first[ok] - W) if ok.sum() > .12 * u else known[-1] if known else None)
        start = max(start, e)
    n = above(q + way * np.where(P.side > 0, -2.5, np.where(P.side < 0, 2.5, 0))[:, None])
    f = np.maximum(-way[:, 0], 0) ** (2 / ROUND)
    z, share = P.x[:, 2].copy(), np.clip(f / .4 - .75, 0, 1)
    for v, line in enumerate(known):
        if line is None:
            share[n == v] = 0
        else:
            on = n == v
            zm = np.interp(P.x[on, 1], S.rows, S.zm)
            z[on] = zm - (zm - np.interp(P.x[on, 1], *line)) * f[on]
    return z, share


class Shape:
    """The hair of the head as one closed piece; `ends`: its points where a layer of locks or all of it ends. others:
    pieces that hang from it; reach: how far its outline may move, in units."""
    def __init__(self, H, Q, others, reach=.2):
        self.Q, self.K, V, u = Q, H.skull, H.V, H.u
        K = self.K
        Q.x = cover(K, Q.x, Q.t)
        lines = Q.folds()
        self.tips = heights(Q, lines)
        P = Layers(Q, lines, self.tips)
        self.t, self.old, self.over, self.sight = P.t, P.old, P.over, P.sight
        P.sight.snap(Q)
        z, share = behind(H, P, Q, lines)
        known = share * (np.abs(P.x[:, 0]) < .35 * u)
        ease = 1 - .9 * known
        keep = lambda x: P.sight.clear(K, x, self.t, .02, ease)
        x = P.sight.kept(P.x + P.sight.way * (P.high * (1 - share))[:, None] * u)
        x[:, 2] += (z - P.x[:, 2]) * share
        self.x = self.lipped(keep(P.sight.inside(x)))
        # What the side view has above the cap is a tail in the others, too
        top = int(H.S.hair["side"].any(1).argmax())
        tail = {k: grown(m, .08 * u) | (k != "side") & (np.arange(V.R)[:, None] < top) for k, m in H.P.tail.items()}

        def outline(reach):
            """The points at the head's outline put on the picture's; that is their place from now on."""
            x = fitted(V, [self.closed()] + others, reach=reach, tips=.32, leave=tail)[0][0][:len(self.x)]
            x = self.x + (x - self.x) * (1 - known)[:, None]
            on = np.linalg.norm(x - self.x, axis=1) > .005 * u
            on[Q.edge] = False
            P.sight.home[on] = x[on]
            return self.lipped(keep(x))

        self.x = outline(reach)
        # The outline stays as it is now, the facets inside it take the picture's light
        parts = [self.closed()] + others
        still = np.any([at_edge(V, k, self.x, *drawn(V, parts, k))[1] for k in V.mask], 0)
        still[Q.edge] = True
        x = relief(H, Q, P, self.x, still, known)
        x = self.lipped(keep(poked(K, keep(x), self.t, ease=ease)))
        self.x = x
        last = lambda x: poked(K, behind_ears(V, x), self.t, .02)            # and nothing of the head shows
        tries = [last(x), last(outline(reach / 2))]
        fits = [overlap(V, [self.closed(x)] + others) for x in tries]
        self.x = tries[int(fits[1] > fits[0])]
        self.ends = np.union1d(Q.edge, [v for a, b, _, _ in lines for v in (a, b)]).astype(int)

    def points(self, least=.4):
        """The tips of the locks that the side view sees best."""
        i, side = np.array([v for v, far in self.tips.items() if far > least], int), self.sight.names.index("side")
        return self.x[i[self.sight.sure[i] & (self.sight.best[i] == side)]]

    def lipped(self, x, least=.04, under=.015, turns=8):
        """The upper side of a ledge stands out over the lower one, by `least` units, wherever the head pushed that,
        and the lower one stays under every facet of the upper side."""
        u, K = self.Q.u, self.K
        low = np.nonzero(self.over != np.arange(len(self.old)))[0]
        top = self.over[low]
        n = self.Q.n[self.old[top]]
        x[top] += n * np.maximum(least * u - ((x[top] - x[low]) * n).sum(1), 0)[:, None]
        i, f = np.nonzero((self.t[:len(self.Q.t)] == top[:, None, None]).any(2))
        for turn in range(turns):
            over = ((x[low[i]] - x[top[i]]) * (m := outward(x, self.t[f])[0])).sum(1) + under * u
            if not (over > 1e-3 * u).any():
                break
            for j in np.argsort(over):
                if over[j] > 0:
                    if turn < turns // 2:
                        x[low[i[j]]] -= m[j] * over[j]
                    else:
                        x[top[i[j]]] += m[j] * over[j]
            x[low] += K.lift(x[low], .02 * u)
        return x

    def closed(self, x=None):
        """Outer side with its steps, rim and inner side: points and triangles. x: other places for its points."""
        Q, n, x = self.Q, len(self.Q.x), self.x if x is None else x
        inner, t = Q.closed(x[:n], self.room(x[:n]))
        rest = t[len(Q.t):].copy()
        rest[rest >= n] += len(self.old) - n
        return np.concatenate([x, inner[n:]]), np.concatenate([self.t, rest])

    def room(self, x, most=.3):
        """How far it is from points down to the head, where that is no more than `most`, in units; else 0."""
        K, u, far = self.K, self.Q.u, np.arange(.02, most + .1, .02)
        on = np.linalg.norm(K.lift(x[:, None] - self.Q.n[:, None] * far[:, None] * u, .02 * u), axis=2) > 0
        return np.where(on.any(1), np.minimum(far[on.argmax(1)], most), 0) * u


def behind_ears(V, x, by=.05, edge=.05):
    """Points where the side view shows the skin of the ear go under it."""
    u, z = V.u, np.arange(2 * V.W) + .5 - V.W
    skin = V.ear_of("side").any(1)[:, None] & (np.abs(z - V.q["ear_z"]) < .35 * u) & np.isfinite(V.depth["side"])
    ear = away(skin & ~V.mask["side"], 2 * edge * u) > edge * u
    row, col = np.clip(x[:, 1].astype(int), 0, V.R - 1), np.clip((x[:, 2] + V.W).astype(int), 0, 2 * V.W - 1)
    far = np.where(ear[row, col], np.maximum(V.depth["side"][row, col] - by * u, 0), np.inf)
    return np.stack([np.clip(x[:, 0], -far, far), x[:, 1], x[:, 2]], 1)


def held_in(H, x, by=.02, turns=3):
    """Points that stand out of the hair's outline in a view come back to it."""
    V, u, W, x = H.V, H.u, H.V.W, x.copy()
    edge = {k: signed(closed(V.may(k), .05 * u) | V.mask[k], 1.5 * u) for k in V.mask}
    for _ in range(turns):
        for k, f in edge.items():
            side, sign = k == "side", 1 if k == "front" else -1
            a = 2 if side else 0
            col, row = x[:, a] + W - .5, x[:, 1] - .5
            d = bilinear(f, row, col)
            deep = V.depth[k][np.clip(x[:, 1].astype(int), 0, V.R - 1), np.clip((col + .5).astype(int), 0, 2 * W - 1)]
            near = np.abs(x[:, 0]) if side else x[:, 2] * sign
            out = (d < -by * u) & (d > -.4 * u) & (near > deep - .04 * u) & (side | (near > (V.q["ear_z"] - .2 * u) * sign))
            gy, gx = (bilinear(f, row + i, col + j) - bilinear(f, row - i, col - j) for i, j in ((1, 0), (0, 1)))
            l = np.maximum(np.hypot(gx, gy), 1e-6)
            m = np.where(out & (l > 1.2), -d, 0)
            x[:, a] += gx / l * m
            x[:, 1] += gy / l * m
    return x
