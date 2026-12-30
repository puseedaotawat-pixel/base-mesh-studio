"""The pointed ends of the locks round a short, smooth hair: taken off the hair's outline before the solid is made, which
would turn them into blunt horns, and put back as curved locks that lie on it and turn out at their ends.
"""
import copy

import numpy as np

from hair_loft import rings_body
from hair_pixels import away, joined, labels, nearest_surface
from hair_spikes import Spikes, evenly
from hair_views import Parts, Shell
from sheet import opened

WIDE = .24              # a pointed end is narrower than twice this, in units
FAR = .08               # it stands out from the round hair by so much at least
AREA = .012             # and is at least so large, in units squared
MANY = 6                # so many of them make a spiky hair
SHORT = .25             # a short hair: no more of it below the chin in the front view, in units squared
LOW = .4                # what ends lower at the back, so near the chin's row, is the hair on the nape
SIDES = 6


def short(V):
    """Whether the hair ends about the chin."""
    return (V.mask["front"] & (np.arange(V.R)[:, None] > V.chin)).sum() < SHORT * V.u ** 2


class Points(Spikes):
    """`core`: the hair's views, parts and shell without the pointed ends, `tips`: these; see also grown(). Without
    many of them the core is the hair as it is and there are no tips."""
    def __init__(self, H, loops):
        """H: a hair_trace.Known; loops: the curls, see hair_solid.curls."""
        self.H, self.V, self.u, self.core, self.tips = H, H.V, H.u, H, None
        V, u = H.V, H.u
        self.ends = {k: self.standing(k, loops) for k in V.mask}
        tips = {k: self.found(k) for k in V.mask}
        if len(tips["front"]) + len(tips["side"]) < MANY:
            return
        self.core = core = copy.copy(H)
        core.V = copy.copy(V)
        core.V.mask = {k: m & ~self.ends[k] for k, m in V.mask.items()}
        core.P = Parts(core.V)
        core.S = Shell(core.P)
        self.tips = tips

    def standing(self, k, loops):
        """The pixels of a view's pointed ends."""
        V, u, m = self.V, self.u, self.V.mask[k]
        row, round_ = np.arange(V.R)[:, None], opened(m, WIDE * u)
        free = m & ~round_ & ~np.isfinite(V.depth[k]) & ~self.H.P.tail[k] & (row < V.chin)
        if k == "side":                 # what hangs before the ears stays with the hair over the forehead
            free &= (V.x < V.q["ear_z"]) & (row < V.chin - LOW * u) | (row < self.H.S.top + .1 * u)
        elif k == "front":              # and the end of a lock between the eyes
            free |= m & ~round_ & (np.abs(V.x) < .4 * u) & (row > V.iris - .8 * u) & (row < V.iris + .3 * u)
        for c in loops:
            free &= ~c["pixels"].get(k, np.zeros_like(m))
        lab, far = labels(opened(free, .02 * u)), away(~round_, 2 * u)
        n, most = np.bincount(lab.ravel()), np.zeros(lab.max() + 1)
        np.maximum.at(most, lab.ravel(), far.ravel())
        good = (n > AREA * u * u) & (most > FAR * u)
        good[0] = False
        return joined(free, good[lab]) & (away(~good[lab], .1 * u) < .04 * u)

    def found(self, k):
        """The tips of a view, see Spikes.cut; what has none is no end."""
        V, u, out = self.V, self.u, []
        rest = V.mask[k] & ~self.ends[k]
        far, lab = away(~rest, 2 * u), labels(self.ends[k])
        n = np.bincount(lab.ravel())
        for i in np.nonzero(n > AREA * u * u)[0]:
            line, got = self.free_edge(lab == i, rest) if i else None, []
            if line is not None:
                y, x = np.clip(line[:, 1].astype(int), 0, V.R - 1), np.clip((line[:, 0] + V.W).astype(int), 0, 2 * V.W - 1)
                got = self.cut(line, far[y, x])
            out += got
            if i and not got:
                self.ends[k] &= lab != i
        return out

    def grown(self, cap):
        """The locks on the round hair `cap` (points, triangles): one for every tip of the front and the back view, as
        deep as the side view has it, and what else the side view shows above and behind the head. No view tells how far
        from the middle those behind lie."""
        V, S, u, tips, (p, t) = self.V, self.core.S, self.u, self.tips, cap
        if not tips:
            return []
        self.parts, shape = [], (V.R, 2 * V.W)
        self.faces = {(0, sx): nearest_surface(p[:, 2] + V.W, p[:, 1], sx * p[:, 0], t, shape) for sx in (1, -1)}
        self.faces[2, 1] = nearest_surface(p[:, 0] + V.W, p[:, 1], p[:, 2], t, shape)
        self.faces[2, -1] = nearest_surface(p[:, 0] + V.W, p[:, 1], -p[:, 2], t, shape)
        front = tips["front"] + [s for s in tips.get("back", []) if not any(
            np.linalg.norm(s["tip"] - f["tip"]) < .15 * u for f in tips["front"])]
        left = list(tips["side"])
        for s in front:
            root = (s["a"][0] + s["b"][0]) / 2
            y, x = int(s["tip"][1]), int(s["tip"][0] + V.W)
            if abs(s["tip"][0]) < .4 * u and np.isfinite(V.depth["front"][y, x]) and s["tip"][1] > V.iris - .8 * u:
                skin = V.depth["front"][y, x] + .06 * u         # it hangs before the face
                self.parts.append(self.lock(s, 0, max(self.lies(2, 1, root[1], root[0]) or skin, skin) - .02 * u, skin, thick=.35))
                continue
            z = float(np.interp(root[1], S.rows, S.zm))
            up = s["tip"][1] < S.top + .1 * u
            twin = min((d for d in left if up and abs(d["tip"][1] - s["tip"][1]) < .15 * u),
                       key=lambda d: abs(d["tip"][1] - s["tip"][1]), default=None)
            if twin:
                left = [d for d in left if d is not twin]
                self.parts.append(self.lock(s, 0, (twin["a"][0, 0] + twin["b"][0, 0]) / 2, twin["tip"][0]))
            else:                       # hair points a little back
                wide = np.linalg.norm(s["a"][0] - s["b"][0]) / 2
                if s["tip"][1] > V.iris:                    # beside an ear: before or behind it
                    z1 = self.inside(s["tip"][1], z, .7 * wide)
                    z0 = self.inside(root[1], z1, .7 * wide)
                else:
                    z0 = self.inside(root[1], z, wide)
                    z1 = z0 - (.1 if up else .35) * s["far"]
                self.parts.append(self.lock(s, 0, z0, z1, not up))
        above = [s for s in left if s["tip"][1] < S.top + .1 * u]
        self.parts += [self.lock(s, 2, 0., 0.) for s in above]
        behind = sorted((s for s in left if not any(s is a for a in above)), key=lambda s: s["tip"][1])
        for i, s in enumerate(behind):          # in turns one near the middle, bent aside, and one on either side
            x = .5 * float(np.interp(s["tip"][1], S.rows, S.hx))
            for sx in (1, -1) if i % 2 else (.3 - .6 * (i % 4 > 1),):
                self.parts.append(self.lock(s, 2, sx * x, sx * x + np.sign(sx) * (.4 if i % 2 else 1.4) * s["far"], True, .22))
        return self.parts

    def inside(self, row, z, wide):
        """The place nearest to z where the side view has hair in a row, and beside it as far as wide where it can."""
        m = self.V.mask["side"][int(np.clip(row, 0, self.V.R - 1))]
        on = np.nonzero(m)[0] + .5 - self.V.W
        if not len(on):
            return z
        gaps = np.nonzero(~m)[0] + .5 - self.V.W
        room = np.minimum(np.abs(on[:, None] - gaps[None]).min(1), wide)
        return float(on[(np.abs(on - z) + 3 * (wide - room)).argmin()])

    def lies(self, axis, way, row, d):
        """How far out the round hair reaches in a row, d deep, or None if it has nothing there. axis: as for a
        lock, way: to which end of it."""
        R, W = self.V.R, self.V.W
        far = self.faces[axis, int(way)][int(np.clip(row, 0, R - 1)), int(np.clip(d + W, 0, 2 * W - 1))]
        return way * float(far) if np.isfinite(far) else None

    def lock(self, s, axis, d0, d1, laid=False, least=.02, n=3, thick=.75):
        """A curved lock between both edges of a tip, d0 deep at its root and d1 at its tip. axis: what of space runs
        across the view; laid: it comes down from above on the round hair; least: half its width across the view at its
        root, at least; thick: how thick it is against its width."""
        u, a, b = self.u, evenly(s["a"], n + 1)[:n], evenly(s["b"], n + 1)[:n]
        c, e = (a + b) / 2, (a - b) / 2
        wide = np.linalg.norm(e[0])
        t = np.linspace(0, 1, n + 1)[:n]
        flat = np.maximum(thick * np.linalg.norm(e, axis=1), least * u * (1 - t))
        out = np.sign(s["tip"][0] - c[0, 0]) or 1.
        if laid:
            up, top = [], -1. if e[0, 1] > 0 else 1.        # which edge lies outside
            long = next((l for l in (.7, .55, .42, .3) if self.lies(axis, out, c[0, 1] - l * u, d0) is not None), .2)
            for rise, high, deep in ((1, .02, .03), (.66, .035, 0), (.36, .05, -.01)):     # narrow where it comes up
                far = self.lies(axis, out, c[0, 1] - rise * long * u, d0)
                far = c[0, 0] - .1 * out * u if far is None else far
                up.append((far - out * deep * u, c[0, 1] - rise * long * u, out * top * high * u))
            c = np.concatenate([[q[:2] for q in up], c])
            e = np.concatenate([[(q[2], 0.) for q in up], e])
            flat, t = np.concatenate([flat[0] * np.array([.1, .55, .85]), flat]), np.concatenate([[0, 0, 0], t])
        else:
            back = c[0] - s["tip"]
            back /= max(np.linalg.norm(back), 1e-9)
            c, e = np.concatenate([[c[0] + back * .3 * u], c]), np.concatenate([[e[0] * .8], e])
            flat, t = np.concatenate([flat[:1], flat]), np.concatenate([[0], t])
        w = np.arange(SIDES) * 2 * np.pi / SIDES

        def place(p, d):
            q = np.zeros(p.shape[:-1] + (3,))
            q[..., axis], q[..., 1], q[..., 2 - axis] = p[..., 0], p[..., 1], d
            return q
        rings = [place(p + np.cos(w)[:, None] * h, d0 + (d1 - d0) * v ** 1.5 + np.sin(w) * f)
                 for p, h, v, f in zip(c, e, t, flat)]
        return rings_body([*rings, [place(s["tip"], d1)]])
