"""The fringe: where the hair ends on the forehead, read anew from the front view, and its locks made as pointed ones."""
import copy

import numpy as np

from hair_fit import outline
from hair_loft import rings_body
from hair_pixels import away, bilinear, filled_depth, grown, joined, nearest_surface
from hair_views import spans
from sheet import blur, opened, soft


def eyes(V):
    """The marks of the eyes from the middle of the head, in the views' own rows and columns: how far their inner and
    outer corners are from the middle, and the row of their upper lids."""
    p, zero = V.q["data"]["points"], next(v for v in V.q["views"] if v["name"] == "front")
    top = V.q["iris"] - p["iris"]["left"][1]
    far = lambda k: abs(p[k]["right"][0] - p[k]["left"][0]) / 2
    return far("eye_inner"), far("eye_outer"), p["eye_top"]["left"][1] + top


def forehead(V):
    """Where the front view may show the ends of a fringe: the bare head above the eyes, down to the nose between them."""
    u, x, y = V.u, V.x, V.y
    inner, outer, lid = eyes(V)
    low = np.where(np.abs(x) < inner - .02 * u, V.iris + .3 * u, np.where(np.abs(x) < outer + .12 * u, lid - .06 * u, V.iris - .1 * u))
    return np.isfinite(V.skulls["front"]) & V.on["front"] & (y < low)


def lids(V):
    """The eyes with their lashes, as boxes: no hair there, and the line of the fringe goes on along them."""
    inner, outer, lid = eyes(V)
    far = np.abs(V.x)
    return (far >= inner - .02 * V.u) & (far < outer + .12 * V.u) & (V.y >= lid - .06 * V.u) & (V.y < V.iris + .3 * V.u)


def brows(V):
    """The pixels of the brows, where the picture shows them whole."""
    m = np.zeros((V.R, 2 * V.W), bool)
    for b in V.q.get("brows", ()):
        for dx, y0, y1 in b:
            c = int(np.floor(dx + V.W))
            m[max(int(y0) - 1, 0):int(y1) + 2, max(c - 1, 0):c + 2] = True
    return m


def edged(V):
    """The hair of the front view with its edge on the forehead read anew: every pixel there is hair or skin, whichever
    of the two colours round it is the nearer one, and what is darker than hair is hair too (the ends of the locks)."""
    u, a, m, there, brow = V.u, V.pic["front"], V.mask["front"], forehead(V), brows(V)
    sure = m & (away(m, .5 * u) > .05 * u)
    bare = there & ~m & ~brow & V.skinny["front"] & (away(~m, .5 * u) > .04 * u)
    if sure.sum() < .1 * u * u or bare.sum() < .02 * u * u:
        return m

    def around(which, r):
        w = soft(which.astype(float), r * u)
        return soft(np.where(which[..., None], a, 0), r * u) / np.maximum(w, 1e-6)[..., None], w
    (hair, _), (skin, w) = around(sure, .25), around(bare, .25)
    skin = np.where(w[..., None] > .01, skin, np.median(a[bare], 0))
    d = hair - skin
    share = ((a - skin) * d).sum(-1) / np.maximum((d * d).sum(-1), 1)
    new = np.where(there, soft((np.clip(share, 0, 1) * ~brow), .012 * u) > .5, m)
    new = np.where(there, joined(opened(new, .015 * u), sure), new)
    # What is no hair hangs together with the skin of the face: a bright spot amid the hair is its shine
    return np.where(there, ~joined(there & ~new, bare), m)


def changed(V, new):
    """The views V with another mask of the hair in front."""
    old, out = V.mask["front"], copy.copy(V)
    for name in ("mask", "worn", "cover", "over", "skinny", "plain", "unsure"):
        setattr(out, name, dict(getattr(V, name)))
    out.mask["front"] = new
    for name in ("worn", "cover", "over", "skinny", "unsure"):
        getattr(out, name)["front"] = getattr(V, name)["front"] & ~(new & ~old)
    out.plain["front"] = V.plain["front"] & new
    return out


def cleared(V):
    """The views V with the edge of the fringe as edged() reads it."""
    new = edged(V)
    return V if (new == V.mask["front"]).all() else changed(V, new)


# ------------------------------------------------------------------ the locks

def edge(V):
    """The line where the hair ends on the forehead, from the left to the right (from the middle, row)."""
    u, there, eye = V.u, forehead(V), lids(V)
    hair = V.mask["front"] & there
    lines = [l for l in outline(opened(there & ~hair | eye, .02 * u)) if len(l) > .6 * u]
    near, best = grown(hair, 1.5), []
    for line in lines:
        at = lambda dy, dx: near[np.clip(line[:, 1].astype(int) + dy, 0, V.R - 1), np.clip(line[:, 0].astype(int) + dx, 0, 2 * V.W - 1)]
        on = at(0, 0) | at(-1, 0) | at(0, -1) | at(-1, -1)
        if on.all() or not on.any():
            continue
        line, on = (np.roll(q, -int(np.argmin(on)), 0) for q in (line, on))
        for a, b in zip(*spans(on)):
            if b - a > max(len(best), .6 * u):
                best = line[a:b]
    if not len(best):
        return None
    p = np.stack([blur(best[:, j:j + 1], .015 * u, 0)[:, 0] for j in (0, 1)], 1) - (V.W, 0)
    return p if p[0, 0] < p[-1, 0] else p[::-1]


def turns(y, least):
    """Where a line goes up and down in turns: the places of its highest and lowest points, small waves left out, from
    its highest one outwards on both sides; y: its rows. Returns the notches between the locks (their numbers)."""
    first = int(y.argmin())

    def side(v):
        """The notches after the first one, with the tip before each."""
        out, tip, top = [], 0, None
        for i in range(1, len(v)):
            if top is None:                 # downwards: until it comes up again
                tip = i if v[i] > v[tip] else tip
                top = i if v[tip] - v[i] > least else None
            elif v[i] < v[top]:
                top = i
            elif v[i] - v[top] > least:
                out.append(top)
                tip, top = i, None
        return out + ([top] if top is not None else [])
    return [first - i for i in side(y[:first + 1][::-1])][::-1] + [first] + [first + i for i in side(y[first:])]


def locks(V, least=.035, narrow=.07, split=.1):
    """The locks of the fringe: for each its left edge `a` and its right edge `b`, from the notches beside it down to its
    `tip`. least: how far a tip hangs below its notches at least; narrow: how wide it is there at least; split: how far
    the tips of two of them are apart at least, all in units."""
    line, u, out = edge(V), V.u, []
    if line is None:
        return out
    inner, outer, lid = eyes(V)

    def point(a, b):
        """The tip between two notches: the corner that reaches farthest down and away from the middle between both."""
        q, middle = line[a:b + 1], (line[a] + line[b]) / 2
        return a + int((np.linalg.norm(q - middle, axis=1) * (q[:, 1] > middle[1]) + .5 * (q[:, 1] - middle[1])).argmax())
    at = turns(line[:, 1], least * u)
    while True:                             # two tips side by side are one lock with a split end
        tips = line[[point(a, b) for a, b in zip(at, at[1:])]].reshape(-1, 2)
        close = np.linalg.norm(np.diff(tips, axis=0), axis=1) < split * u
        if not close.any():
            break
        at.pop(int(close.argmax()) + 1)
    for a, b in zip(at, at[1:]):
        t, middle = point(a, b), (line[a] + line[b]) / 2
        x, y = line[t]
        if inner < abs(x) < outer + .12 * u and y > lid - .1 * u:       # it goes on over the eye, which hides its end
            continue
        if min(t - a, b - t) > 1 and np.linalg.norm(line[a] - line[b]) > narrow * u:
            # What rounds the mask's corners took off the point is put back, and both edges run straight to it
            tip = line[t] + (line[t] - middle) / np.linalg.norm(line[t] - middle) * .035 * u
            near = lambda e: np.concatenate([e[:1], e[1:][np.linalg.norm(e[1:] - line[t], axis=1) > .07 * u], [tip]])
            out.append({"a": near(line[a:t + 1]), "b": near(line[t:b + 1][::-1]), "tip": tip})
    return out


def along(line, f):
    """The place a share f of the way along a line of points."""
    l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return np.array([np.interp(f * l[-1], l, v) for v in line.T])


def inside(line, x, y):
    """Which pixels lie in a closed line."""
    p, q, on = line, np.roll(line, -1, 0), np.zeros(x.shape, bool)
    for (x0, y0), (x1, y1) in zip(p, q):
        if y0 != y1:
            on ^= ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return on


class Fringe:
    """The fringe of a hair in locks: `all` of them, `full` the views with all of its edge, `core` those without the
    locks' ends, from which the hair behind them is made; see grown()."""
    def __init__(self, V):
        self.full = V = cleared(V)
        self.u, self.all, self.core = V.u, locks(V), V
        if not self.all:
            return
        gone = np.zeros_like(V.mask["front"])
        for s in self.all:
            gone |= inside(np.concatenate([s["a"], s["b"][::-1]]) + (0, -.03 * V.u), V.x, V.y - .06 * V.u)
        self.core = changed(V, V.mask["front"] & ~grown(gone, 1))

    def grown(self, cap, rise=.34, bulge=.06, off=.045):
        """The locks before the hair `cap` (points, triangles): each starts under its surface, comes out of it above the
        notches and hangs down to its tip before the forehead. rise: how far above the notches it starts; bulge: how
        much its middle stands out; off: how far its tip is from the skin, all in units."""
        V, u, W, (p, t), out = self.full, self.u, self.full.W, cap, []
        near = nearest_surface(p[:, 0] + W, p[:, 1], p[:, 2], t, V.mask["front"].shape)
        skin = V.skulls["front"]
        hair, bare = (soft(filled_depth(d), .02 * u) for d in (near, skin))

        def foremost(r):
            """The nearest of what is hair round every pixel."""
            d, r = np.where(np.isfinite(near), near, -np.inf), max(1, int(round(r * u)))
            for axis in (0, 1):
                d = np.max([np.roll(d, i, axis) for i in range(-r, r + 1)], 0)
            return np.where(np.isfinite(d), d, hair)
        ahead, edge_of = foremost(.04), foremost(.12)   # (the hair curls in at its lower edge, which a lock hides)
        look = lambda d, q: bilinear(d, q[..., 1] - .5, q[..., 0] + W - .5)
        top = float(np.nonzero(V.mask["front"].any(1))[0].min())
        for s in self.all:
            a, b, tip = s["a"], s["b"], s["tip"]
            high = min(a[0, 1], b[0, 1]) - rise * u
            middle = (a[0] + b[0]) / 2
            lean = np.clip(-middle[0] / max(middle[1] - top, .3 * u), -.6, .6)      # towards the crown
            up = lambda e: np.array([e[0] + lean * (e[1] - high), high])
            root = up(a[0]) * .75 + up(b[0]) * .25, up(b[0]) * .75 + up(a[0]) * .25
            c, rings, skin_there = np.linspace(0, 1, 5)[:, None], [], float(look(bare, tip)) + off * u
            across = np.concatenate([c ** 0, c, c * c], 1)
            even = across @ np.linalg.pinv(across)                  # a smooth curve through depths across the lock
            for f in (-1, -.45, 0, .4, .75):        # -1: its root, 0: at its notches, 1: its tip
                l, r = ((e[0] * (1 + f) - q * f) if f < 0 else along(e, f) for e, q in zip((a, b), root))
                q = l * (1 - c) + r * c                             # across it, from its left edge to its right one
                deep = max(-f, 0)                                   # above the notches it sinks into the hair
                arch = np.sin(np.pi * c[:, 0]) * min(bulge * u, .3 * np.linalg.norm(r - l)) * np.interp(f, (-1, 0, .75), (.3, .4, 1))
                under = look(bare, q)
                if f <= 0:
                    z = notch = even @ look(edge_of if f == 0 else ahead, q) + (.008 - .08 * deep) * u
                else:
                    z = notch * (1 - f * f) + skin_there * f * f
                    z += np.clip((look(ahead, q) - z - arch)[1:-1].max(), 0, .06 * u)      # the hair behind stays behind it
                z = np.maximum(z, under + .03 * u) + arch
                back = np.array([[*q[2], max(z[2] - arch[2] - .07 * u, under[2] + .005 * u)]])
                rings.append(np.concatenate([np.concatenate([q, z[:, None]], 1), back]))
            rings.append(np.array([[*tip, skin_there]]))
            out.append(rings_body(rings))
        return out
