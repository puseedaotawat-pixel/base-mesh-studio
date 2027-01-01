"""Long hair that falls loose down the back, as one closed body: as wide as the view from behind has it, with every
tip of a lock at its lower edge, and from the side as far back and as far ahead as the side view has it.

A tail (hair_locks.Tail) is round and narrow. Loose hair is a curtain: it is bent round the back, its middle farthest
behind and its edges beside the arms.
"""
import numpy as np

from hair_locks import falls
from hair_pixels import away, drop, signed
from hair_solid import biggest, nets, reduce, ridge
from hair_views import lay
from sheet import closed, opened, soft

CELL = .04              # a cell's side, in units
THICK = .3              # how thick the curtain is
ABOVE = .8              # it begins so far above the place where the hair leaves the head, inside the hair of the head
OVER = .025             # and stands out of that hair by so much below it
LONG = 1.5              # it reaches so far below the chin at least
MOST = 1500             # triangles
SMOOTH = .03            # how far its outline is evened out, in units
FORWARD = .6            # towards the tips its outside runs forward by so much for every row at most
BACKWARD = .5           # and from the head down it runs out backward by so much at most
ROUND, FULL = 2.3, .93  # its sections are parts of such a curve (see hair_views.ROUND): so much of the half


def falling(H):
    """Whether the hair hangs loose down the back, and the pictures show it from the side and from behind."""
    V, P = H.V, H.P
    if not {"side", "back"} <= set(V.mask) or P.root is None or P.root < V.chin - .6 * V.u:
        return False
    low = np.nonzero(P.tail["back"].any(1))[0]
    if not len(low) or low[-1] < V.chin + LONG * V.u:
        return False
    # Two bunches beside the back leave its middle free
    middle = V.mask["back"][int(V.chin + .5 * V.u):int(V.chin + LONG * V.u), int(V.W - .3 * V.u):int(V.W + .3 * V.u)]
    return middle.mean() > .8 and falls(H)


class Fall:
    """`parts`: the curtain, as points and triangles."""
    def __init__(self, H):
        self.V, self.root = H.V, H.P.root
        V, u, c = H.V, H.V.u, CELL * H.V.u
        self.u, self.top = u, max(H.P.root - ABOVE * u, 1)
        m = self.across(H)
        zb, zf = self.depths(H)
        rows = np.nonzero(m.any(1))[0]
        x = np.nonzero(m.any(0))[0]
        X = np.arange(x[0] - V.W - 3 * c, x[-1] - V.W + 4 * c, c)
        Y = np.arange(rows[0] - 3 * c, rows[-1] + 4 * c, c)
        Z = np.arange(zb[rows].min() - 3 * c, zf[rows].max() + THICK * u + 4 * c, c)
        rear, half, edge = self.bent(m, zb, zf)
        at = lambda a: self.on(a, X, Y)[:, :, None]
        middle, half, edge = at(rear) + THICK / 2 * u, at(half), at(edge)
        value = np.minimum(half - np.abs(Z[None, None] - middle), edge)
        bare = V.depth["back"]          # it lies on the back, not in it
        skin = np.where(np.isfinite(bare), -bare, 9e3) - .03 * u
        value = np.minimum(value, self.on(skin, X, Y)[:, :, None] - Z[None, None])
        p, q = nets(value.astype(np.float32), np.array([X[0], Y[0], Z[0]]), c)
        p, t = biggest(p, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])[:, ::-1], .01)
        self.parts = [reduce(p, t, MOST, np.ones(len(t)))]

    def on(self, a, X, Y):
        """A picture of the view from behind at the places of the cells."""
        from hair_pixels import bilinear
        return bilinear(a, Y[None] - .5, X[:, None] + self.V.W - .5)

    def across(self, H):
        """Where the curtain is, seen from behind: what the view from behind shows, and beside the body the front view."""
        V, u, row = self.V, self.u, np.arange(self.V.R)[:, None]
        m = V.mask["back"] & (row > self.top)
        m &= opened(m, .3 * u) | (row > self.root)             # inside the hair of the head no single locks
        beside = V.mask["front"] & ~np.isfinite(V.depth["front"]) & (row > V.chin + .3 * u) if "front" in V.mask else m
        beside &= row > self.root
        m = closed(m | opened(beside, .05 * u) & (away(~m, .2 * u) < .15 * u), .05 * u) & (V.on["back"] | V.on.get("front", m))
        m = ~drop(~(soft(m.astype(float), SMOOTH * u) > .5), (.12 * u) ** 2)
        return drop(m, (.3 * u) ** 2)

    def depths(self, H):
        """The first and the last column of the hair in the side view, for every row."""
        V, u, row = self.V, self.u, np.arange(self.V.R)
        m = V.mask["side"] & (V.x < V.q["ear_z"] + .1 * u) & (row[:, None] > self.top)
        m = drop(m, (.15 * u) ** 2)
        ok = m.any(1)
        zb = np.where(ok, m.argmax(1) - V.W, np.nan)
        zf = np.where(ok, 2 * V.W - m[:, ::-1].argmax(1) - V.W, np.nan)
        # The last rows are single tips: the edges go on as they came
        n = m.sum(1)
        full = ok & (n > .45 * np.median(n[ok]))
        zb = lay(row, zb, ok, .05 * u)
        # A lock that begins in the outline with a step comes out from under the hair above it: no ledge runs round there
        zb = soft((np.minimum.accumulate((zb + BACKWARD * row)[::-1])[::-1] - BACKWARD * row)[:, None], .06 * u)[:, 0]
        flat = zb.copy()
        last = int(np.argmin(zb))
        zb[last:] = np.minimum(zb[last:], zb[last] + FORWARD * (row[last:] - last))
        bend = np.clip((row - last) / (.4 * u) + 1, 0, 1)           # and it turns there in a wide bow
        zb = flat * (1 - bend) + lay(row, zb, ok, .2 * u) * bend
        return zb, np.minimum(lay(row, zf, full, .25 * u), 0)

    def bent(self, m, zb, zf):
        """Over the view from behind: how far back the curtain's outside is, half its thickness, and how far inside its
        outline a place lies."""
        V, u, row = self.V, self.u, np.arange(self.V.R)
        wide = np.array([np.abs(np.nonzero(q)[0] + .5 - V.W).max() if q.any() else np.nan for q in m])
        wide = lay(row, wide, np.isfinite(wide), .3 * u)[:, None]
        s = np.clip(np.abs(V.x) / np.maximum(wide, 1), 0, 1)
        bow = lambda s: 1 - (1 - (FULL * s) ** ROUND) ** (1 / ROUND)
        deep = np.maximum(zf - zb - THICK * u * .5, 0)[:, None]
        rear = zb[:, None] + deep * bow(s) / bow(1.)
        rear = rear + OVER * u * np.clip((self.root - .1 * u - row[:, None]) / (.15 * u), -1, 2)
        d = away(m, 1.2 * u)
        r = np.where(m, soft(np.where(m, ridge(d), 0), 2) / np.maximum(soft(m.astype(float), 2), 1e-6), 1.)
        half = np.minimum(np.sqrt(np.maximum(d * (2 * r - d), 0)) * .9, THICK / 2 * u)
        return rear, half, signed(m, .5 * u)

    def taken(self, gone):
        """The pixels of the views that the hair of the head leaves alone (gone), with those of the curtain: a lock that
        hangs down before the body is none of it."""
        V, u = self.V, self.u
        low = np.arange(V.R)[:, None] > max(self.root, V.chin) + .3 * u
        mine = {"side": V.x < V.q["ear_z"] + .1 * u, "front": ~np.isfinite(V.depth["front"]), "back": True}
        return {k: m | V.mask[k] & low & mine[k] for k, m in gone.items()}
