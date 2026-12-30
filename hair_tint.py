"""The colours of the hair, looked up in the pictures: one colour for flat hair, a painting for smooth hair.

Colours are linear light here; hair_paint.screen makes them ready for a picture.
"""
from copy import copy

import numpy as np

from hair_fit import outward, pairs
from hair_paint import linear
from hair_pixels import away, bilinear, drop, grown, joined, labels, tone, without_holes
from sheet import blur, closed, feature, opened, soft, unspilled

LUMA = np.array((.2126, .7152, .0722))
SIZE = 512              # a painting's width and height
WARM = .5               # a colour of the hair that strays so far from the usual one has something of the skin
# The sides an object is painted from: across, down, towards the eye and its sign
AXES = {"front": (0, 1, 2, 1), "back": (0, 1, 2, -1), "right": (2, 1, 0, 1), "left": (2, 1, 0, -1),
        "top": (0, 2, 1, -1), "under": (0, 2, 1, 1)}


def filled(c, m, far, w=1.):
    """Colours known where m, carried on into the rest: the nearest first, then from wider and wider round.
    w: how much each pixel gives away."""
    done, know = m.copy(), m * w
    out, res, r = c * know[..., None], np.where(done[..., None], c, 0), 1.
    while r < far and not done.all():
        b, k = soft(out, r), soft(know, r)
        new = ~done & (k > .08 * np.max(w))
        res[new] = b[new] / k[new][:, None]
        done |= new
        r *= 1.7
    if not done.all():
        res[~done] = (c * m[..., None]).reshape(-1, 3).sum(0) / max(m.sum(), 1)
    return res


def scraps(m, light, u, dark=.22, long=.18):
    """Short dark strokes among the pixels m, such as are left of a line that runs into something else."""
    near = soft(np.where(m, light, 0), .12 * u) / np.maximum(soft(m.astype(float), .12 * u), 1e-6)
    lab = labels(m & (light < near - dark))
    y, x = np.nonzero(lab)
    n, at = lab.max() + 1, lab[y, x]
    size = []
    for v in (y, x):
        lo, hi = np.full(n, 1e9), np.full(n, -1e9)
        np.minimum.at(lo, at, v)
        np.maximum.at(hi, at, v)
        size.append(hi - lo)
    short, ends = np.hypot(*size) < long * u, np.zeros(n, bool)
    ends[np.unique(lab[away(m, .1 * u) < .05 * u])] = True
    short &= ends
    short[0] = False
    return short[lab]


def based(V, share=75):
    """The one colour of flat hair: as light as this share of it at most, so that its tilted facets shade it."""
    c = np.concatenate([linear(V.pic[k][V.plain[k]]) for k in V.mask])
    y = c @ LUMA
    g = np.percentile(y, share)
    return np.median(c[np.abs(y - g) < .04 * g], 0)


class Tint:
    """The hair's colours in every view (`pic`), carried on over the pixels that show something else, and how
    surely each one was seen (`sure`)."""
    def __init__(self, H):
        self.H, self.V, self.levels = H, H.V, {}
        V, u = H.V, H.V.u
        self.u, self.pic, self.sure = u, {}, {}
        for k in V.mask:
            low = int(np.nonzero(V.mask[k].any(1))[0].max() + .3 * u)
            c = linear(V.pic[k])
            alien = opened(V.on[k] & ~V.mask[k] & ~V.skinny[k], .025 * u) | V.worn[k]
            alien[int(V.chin):] = False
            clear, worn = away(~alien, .12 * u), away(~V.worn[k], .3 * u)
            g = soft(V.pic[k], .5).mean(-1)
            black = g <= .62 * np.percentile(g[V.plain[k]], 8)
            m = (V.plain[k] & ~V.over[k] & (clear > max(.06 * u, 3.5)) & (worn > .1 * u) & ~self.foreign(k)
                 & ~grown(opened(black, .03 * u), .02 * u)              # a thin line between two locks belongs to them
                 & ~((g < .8 * np.median(g[V.plain[k]])) & (worn < .25 * u)))
            dim = np.median(g[V.plain[k]]) - .5 * (np.median(g[V.plain[k]]) - np.percentile(g[V.plain[k]], 2))
            m = drop(m & ((clear > .11 * u) | (g > dim)), .1 * u * u)             # the drawn line round all of it
            m &= ~grown(scraps(m, np.log(np.maximum(c.mean(-1), 1e-3)), u), .02 * u)
            inner = away(m, .12 * u) > max(.02 * u, 1.3)
            f = np.tile(c[inner].mean(0) if inner.any() else c.mean((0, 1)), (*c.shape[:2], 1))
            # The thin dark lines between strands give little of their colour away
            light = np.log(np.maximum(c.mean(-1), 1e-3))
            dark = light < (np.median(light[inner]) if inner.any() else 0) - .35
            dark &= ~grown(opened(dark, .07 * u), .05 * u)
            f[:low] = filled(c[:low], inner[:low], 1.2 * u, np.where(dark[:low], .06, 1.))
            self.pic[k], self.sure[k] = f, soft(inner.astype(float), 1)

    def bare(self):
        """The same with every pixel of the hair as the picture has it, also where it shines or lies in the shade."""
        V, out = self.V, copy(self)
        out.pic, out.sure = {}, {}
        for k, m in V.mask.items():
            own, pic = away(m & ~V.worn[k], .1 * self.u) > max(1.2, .02 * self.u), V.pic[k]
            if V.q.get("hat"):      # no ground at the brim
                own, pic = own & (away(V.on[k], .1 * self.u) > .06 * self.u), unspilled(pic, V.on[k])
            out.pic[k], out.sure[k] = filled(linear(pic), own, .6 * self.u), soft(own.astype(float), 1)
        return out

    def ends(self):
        """The same with the pixels of the hair where it ends on the skin, but for those the skin shines into."""
        V, u, out = self.V, self.u, copy(self)
        out.pic, out.sure = dict(self.pic), dict(self.sure)
        f = feature(soft(V.pic["front"], .5))[..., :2]
        warm = np.sqrt(((f - np.median(f[V.plain["front"]], 0)) ** 2).sum(-1))
        own = (away(V.mask["front"] & ~V.worn["front"], .1 * u) > max(1.8, .035 * u)) & (warm < WARM)
        near, w = filled(linear(V.pic["front"]), own, .6 * u), self.sure["front"][..., None]
        out.pic["front"] = self.pic["front"] * w + near * (1 - w)
        out.sure["front"] = np.maximum(self.sure["front"], soft(own.astype(float), 1))
        return out

    def foreign(self, k):
        """Pixels of the hair whose colour is not the hair's: skin between strands, pins, blurred edges of
        something worn."""
        V, u, m = self.V, self.u, self.V.plain[k]
        hair = tone(V.pic[k], V.q["hair"], m)
        light = feature(soft(V.pic[k], .7))[..., 2]
        usual = np.median(light[m])
        bad = m & ((hair > .15) & (light > usual - .12) | (tone(V.pic[k], V.q["skin"], m) < hair))
        shade = m & (light > usual + .1) & (away(~V.skinny[k], .3 * u) < .28 * u)
        pin = m & (hair > .3) & (light > usual - .1)
        pin = grown(drop(closed(pin, .05 * u), (.12 * u) ** 2), .07 * u) & m
        return grown(drop(bad, (.05 * u) ** 2) | drop(shade, (.03 * u) ** 2), max(1, .03 * u)) | pin | self.set_in(k)

    def set_in(self, k):
        """Something small worn in the middle of the hair (a pin, a clip): its spot and the busy lines round it."""
        V, u = self.V, self.u
        odd = drop(V.mask[k] & ~V.plain[k], (.08 * u) ** 2)
        if not odd.any():
            return odd
        lab = labels(odd)
        n = np.bincount(lab.ravel())
        least = lambda d: np.array([0 if i == 0 or not n[i] else d[lab == i].min() for i in range(len(n))])
        inside = ((least(away(~V.skinny[k], .5 * u)) > .25 * u)
                  & (least(away(without_holes(V.mask[k] | V.worn[k]), .5 * u)) > .12 * u))
        odd = inside[lab] & odd
        if not odd.any():
            return odd
        light, r = feature(soft(V.pic[k], .5))[..., 2], .05 * u
        busy = np.sqrt(np.maximum(soft(light * light, r) - soft(light, r) ** 2, 0)) > .13
        return grown(joined((away(~odd, .4 * u) < .3 * u) & busy | odd, odd), max(1, .04 * u))

    def level(self, part, at):
        """The hair's tone row by row in the side view (part: "head" or "tail"), evened out."""
        if part not in self.levels:
            V, u, tail = self.V, self.u, self.H.P.tail["side"]
            m = V.plain["side"] & ~V.over["side"] & (tail if part == "tail" else ~tail)
            m = m if m.any() else V.plain["side"]
            c, n = (self.pic["side"] * m[..., None]).sum(1), m.sum(1).astype(float)[:, None]
            s, w = blur(c, .12 * u, 0), blur(n, .12 * u, 0)
            far = blur(c, 1.5 * u, 0) / np.maximum(blur(n, 1.5 * u, 0), 1e-6)
            q = np.where(w > .05 * u, s / np.maximum(w, 1e-6), far)
            ok, r = w[:, 0] > .02 * u, np.arange(len(q))
            self.levels[part] = np.stack([np.interp(r, r[ok], q[ok, i]) for i in range(3)], 1) if ok.any() else q
        q = self.levels[part]
        return np.stack([np.interp(at, np.arange(len(q)), q[:, i]) for i in range(3)], 1)

    def known(self, p, n):
        """How surely the view that looks at some points most directly shows the hair's own colour there."""
        V, best, out = self.V, np.zeros(len(p)), np.zeros(len(p))
        for k in V.mask:
            column, face = (p[:, 2], np.abs(n[:, 0])) if k == "side" else (p[:, 0], n[:, 2] * (-1 if k == "back" else 1))
            s = bilinear(self.sure[k], p[:, 1] - .5, column + V.W - .5)
            out, best = np.where(face > best, s, out), np.maximum(face, best)
        return out

    def look(self, p, n, exact=4.):
        """The hair's colour at some points with their normals; exact: how much the view that looks straight at
        a point counts before the others."""
        V, H, seen = self.V, self.H, []

        def add(k, column, face, w=1.):
            at = p[:, 1] - .5, column + V.W - .5
            seen.append((w * (np.maximum(face, 0) + .02) ** exact * (.004 + bilinear(self.sure[k], *at)),
                         bilinear(self.pic[k], *at)))

        blend = lambda: sum(g[:, None] * c for g, c in seen) / (1e-30 + sum(g for g, _ in seen))[:, None]
        add("front", p[:, 0], n[:, 2])
        add("side", p[:, 2], np.abs(n[:, 0]))
        if "back" in V.mask:
            if V.q.get("hat"):      # the side view does not see the wings of a cap where they are
                wing = np.clip((np.abs(p[:, 0]) / np.abs(V.q["body"][V.q["body"][:, 1] < V.iris - .3 * self.u][:, 0]).max() - 1) / .1, 0, 1)
                seen[1] = seen[1][0] * (1 - .97 * wing * (np.abs(n[:, 2]) > .05)), seen[1][1]
            add("back", p[:, 0], -n[:, 2])
            return blend()
        # No picture of the back: the side view's colours carried on round the head, and there mostly its tone in that row
        zm, hb = (np.interp(p[:, 1], H.S.rows, v) for v in (H.S.zm, H.S.hb))
        a = np.arctan2(np.abs(p[:, 0]), -(p[:, 2] - zm))
        head = (p[:, 1] < H.S.low) & (p[:, 2] < zm) & (p[:, 2] > zm - 1.15 * hb)
        add("side", np.where(head, zm - hb * np.clip(1 - a / (np.pi / 2), 0, 1) * .9, p[:, 2]), -n[:, 2], .6)
        c, t = blend(), np.clip((-n[:, 2] - .3) / .45, 0, 1)
        t, at = .75 * (t * t * (3 - 2 * t))[:, None], p[:, 1] - .5
        below = p[:, 1] > H.P.root if H.P.root else np.zeros(len(p), bool)
        return c * (1 - t) + np.where(below[:, None], self.level("tail", at), self.level("head", at)) * t


# ------------------------------------------------------------------ a painting

def sides(t, n):
    """The side each triangle is painted from: the one it faces most, evened out with its neighbours."""
    D = np.stack([n[:, i] * sign for _, _, i, sign in AXES.values()], 1) * (1, 1, 1, 1, .75, .75)
    _, _, f, g = pairs(t)
    score = D.copy()
    for _ in range(12):
        best, vote = score.argmax(1), np.zeros_like(D)
        np.add.at(vote, (f, best[g]), 1)
        np.add.at(vote, (g, best[f]), 1)
        score = D + .22 * vote
        score[D < .05] -= 9
    return score.argmax(1)


def laid(x, t, n):
    """The corners of every triangle on a square picture (triangle, corner, xy), in pixels: neighbours painted
    from one side hang together in one rectangle, and the rectangles are as large as all of them can be."""
    side = sides(t, n)
    _, _, f, g = pairs(t)
    same, root = side[f] == side[g], np.arange(len(t))
    f, g = f[same], g[same]
    while True:
        m, new = np.minimum(root[f], root[g]), root.copy()
        np.minimum.at(new, f, m)
        np.minimum.at(new, g, m)
        new = new[new]
        if (new == root).all():
            break
        root = new
    spots, spot = np.unique(root, return_inverse=True)
    axes = np.array([a[:2] for a in AXES.values()])[side]
    at = np.stack([x[t, axes[:, None, 0]], x[t, axes[:, None, 1]]], -1)
    lo, hi, scale = np.full((len(spots), 2), 9e9), np.full((len(spots), 2), -9e9), 3.
    np.minimum.at(lo, spot, at.min(1))
    np.maximum.at(hi, spot, at.max(1))
    while (place := packed(np.ceil((hi - lo) * scale).astype(int) + 5)) is None:
        scale *= .96
    return (at - lo[spot][:, None]) * scale + place[spot][:, None] + 2.5


def packed(w):
    """Where rectangles of the sizes w go in the picture: the tallest first, each as high up as it can lie; None
    if they do not fit."""
    top, place = np.zeros(SIZE, int), np.zeros((len(w), 2), int)
    for i in np.lexsort((-w[:, 0], -w[:, 1])):
        if w[i, 0] > SIZE:
            return None
        y = np.lib.stride_tricks.sliding_window_view(top, w[i, 0]).max(1)
        j = int(y.argmin())
        if y[j] + w[i, 1] > SIZE:
            return None
        top[j:j + w[i, 0]] = y[j] + w[i, 1]
        place[i] = j, y[j]
    return place


def painting(T, x, t, other=None):
    """The hair's picture painted on an object: a square picture (linear), and where the corners of every
    triangle lie in it (triangle, corner, xy), in pixels. other: another Tint, and which triangles have its colours, or a list
    of such pairs."""
    n, a = outward(x, t)
    smooth = np.zeros_like(x)
    for i in range(3):
        np.add.at(smooth, t[:, i], n * a[:, None])
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-12)
    uv = laid(x, t, n)
    who, share = np.full((SIZE, SIZE), -1), np.zeros((SIZE, SIZE, 3))
    cross = lambda a, b: a[..., 0] * b[..., 1] - b[..., 0] * a[..., 1]
    d = cross(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0])
    for i in np.nonzero(np.abs(d) > 1e-9)[0]:
        X, Y = uv[i].T
        u0, u1 = max(int(X.min() - 1), 0), min(int(X.max()) + 2, SIZE)
        v0, v1 = max(int(Y.min() - 1), 0), min(int(Y.max()) + 2, SIZE)
        gx, gy = np.arange(u0, u1) + .5, (np.arange(v0, v1) + .5)[:, None]
        l1 = ((gx - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (gy - Y[0])) / d[i]
        l2 = ((X[1] - X[0]) * (gy - Y[0]) - (gx - X[0]) * (Y[1] - Y[0])) / d[i]
        l0 = 1 - l1 - l2
        on = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        who[v0:v1, u0:u1][on] = i
        share[v0:v1, u0:u1][on] = np.stack([l0[on], l1[on], l2[on]], 1)
    on, colour = who >= 0, np.zeros((SIZE, SIZE, 3))
    corners, by = t[who[on]], share[on][..., None]
    m = (smooth[corners] * by).sum(1)
    p, m = (x[corners] * by).sum(1), m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    colour[on] = T.look(p, m, 5.)
    for tint, own in other if isinstance(other, list) else [other] if other else []:
        its = own[who[on]]
        colour[np.nonzero(on)[0][its], np.nonzero(on)[1][its]] = tint.look(p[its], m[its], 5.)
    return filled(colour, on, 40), uv
