"""The pointed locks at the outline of flat hair, as the front and the back view show them against the background: each
from the notch on its one side over its tip to the notch on the other.
"""
from copy import copy

import numpy as np

from hair_fit import corners, outline, pointed, seen
from hair_pixels import away, bilinear, drop
from sheet import soft

BEND = 1.15             # radians: an outline that turns more than this has the tip of a lock there
NOTCH = -.3             # and one that turns back by this, the end of it
LONG = 1.25             # how long a side of a lock is at most, and
HIGH = .13              # how far it stands out at least, in units
SHARE = .24             # and at least as a share of its width


def ring_of(V, k):
    """The corners of the outlines of a view's hair: closed lines, across and row."""
    u, m = V.u, V.mask[k]
    e = ~drop(~drop(soft(m.astype(float), max(.8, .015 * u)) > .5, (.12 * u) ** 2), (.1 * u) ** 2)
    return [pointed(corners(l, .06 * u), .1 * u) - (V.W, 0) for l in outline(e) if len(l) > .6 * u]


def filled(points, shape, W):
    """The pixels of a polygon (across, row)."""
    y, x = np.mgrid[:shape[0], :shape[1]] + .5
    x, m = x - W, np.zeros(shape, bool)
    for (ax, ay), (bx, by) in zip(points, np.roll(points, -1, 0)):
        if ay != by:
            m ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) / (by - ay) * (bx - ax))
    return m


def open_(V, k, line, way, by=.05):
    """How much of a side of a lock has nothing but background beside it. way: on which hand of the line (from the
    notch to the tip) that is."""
    p = np.concatenate([a + (b - a) * np.linspace(.1, .9, 9)[:, None] for a, b in zip(line, line[1:])])
    d = np.concatenate([np.repeat([b - a], 9, 0) for a, b in zip(line, line[1:])])
    size = np.hypot(*d.T)
    p = p + np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(size, 1e-9)[:, None] * way * by * V.u
    i, j = np.clip(p[:, 1].astype(int), 0, V.R - 1), np.clip((p[:, 0] + V.W).astype(int), 0, 2 * V.W - 1)
    free = ~np.isfinite(V.depth[k][i, j]) & ~V.skinny[k][i, j]
    return float((free * size).sum() / max(size.sum(), 1e-9))


def horns(H, k, hang):
    """The pointed locks of a view: their two sides `a` and `b`, from the notch to the `tip`, and how `far` that
    stands out. hang: the pixels of what hangs from the cap."""
    V, u, out = H.V, H.V.u, []
    beside = V.worn[k] & (away(~V.cover[k], 3) < 2.5)
    for q in ring_of(V, k):
        n = len(q)
        e = np.roll(q, -1, 0) - q
        d = np.roll(e, 1, 0)
        turn = np.arctan2(d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0], (d * e).sum(1))
        for i in np.nonzero(turn > BEND)[0]:
            row, col = int(np.clip(q[i, 1], 0, V.R - 1)), int(np.clip(q[i, 0] + V.W, 0, 2 * V.W - 1))
            if np.isfinite(V.depth[k][row, col]):
                continue
            sides = []
            for way in (-1, 1):
                line, l = [q[i]], 0.
                for j in range(1, n // 2 + 1):
                    a, b = line[-1], q[(i + way * j) % n]
                    s = np.linalg.norm(b - a)
                    if l + s > LONG * u:
                        line.append(a + (b - a) * (LONG * u - l) / s)
                        break
                    line.append(b)
                    l += s
                    if turn[(i + way * j) % n] < NOTCH or turn[(i + way * j) % n] > BEND:
                        break
                sides.append(np.array(line[::-1]))
            a, b = sides
            base = b[0] - a[0]
            wide = np.linalg.norm(base)
            far = abs((q[i] - a[0])[0] * base[1] - (q[i] - a[0])[1] * base[0]) / max(wide, 1e-9)
            if far < max(HIGH * u, SHARE * wide):
                continue
            m = filled(np.concatenate([a, b[-2::-1]]), V.mask[k].shape, V.W)
            if (m & hang).sum() > .3 * m.sum() or (m & beside).sum() > .1 * m.sum() or (m & V.mask[k]).sum() < .7 * m.sum():
                continue
            if min(open_(V, k, a, -1), open_(V, k, b, 1)) < .5:
                continue
            out.append({"a": a, "b": b, "tip": q[i], "far": far, "area": m})
    return out


class Bare:
    """What is known about the hair (`H`), without the pointed locks at its outline: `locks`, those of the front and the
    back view, each with its view `k` and, where the side view shows it, too, with that as its `twin`."""
    def __init__(self, H, hang, net):
        """hang: the pieces that hang from the cap, as points and triangles; net: that of the cap, whose rim has
        pointed locks of its own."""
        V, u = H.V, H.V.u
        see = seen(V, hang) if hang else {k: np.zeros_like(m, int) for k, m in V.mask.items()}
        found = {k: horns(H, k, (see[k] > 0) | H.P.tail[k]) for k in V.mask}
        self.locks, side = [], found.pop("side", [])
        rim = net.q[np.unique([v for e in net.rims for v in e])]
        for k in found:
            at = net.C.at(rim)[bilinear(net.C.view[k][0], *rim.T) > .35][:, :2]
            for s in found[k]:
                if len(at) and np.linalg.norm(at - s["tip"], axis=1).min() < .16 * u:
                    continue
                same = [q for q in self.locks if np.linalg.norm(q["tip"] - s["tip"]) < .22 * u]
                if not same:
                    self.locks.append({**s, "k": k})
                elif s["area"].sum() > 1.3 * same[0]["area"].sum() and len(s["a"]) + len(s["b"]) < 7:
                    same[0].update(s, k=k)
        self.H = copy(H)
        self.H.V = W = copy(V)
        W.mask, used = dict(V.mask), []
        for s in self.locks:
            z = H.S.at(np.array([np.pi / 2 * np.sign(s["tip"][0] or 1)]), np.array([np.searchsorted(H.S.rows, s["tip"][1])]))[0, 2]
            near = [q for q in side if abs(q["tip"][1] - s["tip"][1]) < .1 * u and abs(q["tip"][0] - z) < .85 * u
                    and not any(q is w for w in used)]
            s["twin"] = min(near, key=lambda q: abs(q["tip"][1] - s["tip"][1]), default=None)
            used += [s["twin"]] * bool(near)
            for k in found:
                W.mask[k] = W.mask[k] & ~s["area"]
        for s in used:
            W.mask["side"] = W.mask["side"] & ~s["area"]
