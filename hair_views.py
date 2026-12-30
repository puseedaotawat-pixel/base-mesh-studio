"""The hair in space: its views on one grid (Views), what is a tail and what lies round the head (Parts),
and the rounded shell the hair makes round the head (Shell).

Points are (across, row, ahead) in pixels of the front view, rows downwards; `u` is the distance from the
eyes to the chin. In the side view the face looks to the right.
"""
import copy

import numpy as np

from hair_mask import clearness
from hair_pixels import (away, bilinear, drop, filled_depth, grown, joined, labels, nearest_of, nearest_surface, tone,
                         without_holes)
from hair_tint import LUMA
from sheet import blur, closed, feature, opened, soft

ROUND = 2.3             # the sections of the shell: 2 would be an ellipse, more is squarer
AROUND = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)])       # a pixel's neighbours
TAIL = 1.               # hair that reaches this far below the chin behind the ears may be a tail


def spans(line):
    """The first and the last-but-one place of every run of a line."""
    d = np.diff(np.concatenate([[0], line.astype(int), [0]]))
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]


class Views:
    """All views on one grid: rows of the front view, columns from -W to W: across (front, back) or how far
    ahead (side). For every view: `mask` the hair, `worn` what else is seen near the head, `cover` the larger
    pieces of that, `over` those with what lies close to them, `on` the figure, `pic` its colours, `skinny` what
    looks like skin, `plain` the hair without the dark lines drawn along it, `unsure` where hair in the model is no
    mistake though the picture shows none."""
    def __init__(self, q, lined=False):
        """q: what hair_mask.Masks.known() gives; lined: with the dark line drawn round the hair, and so with the thin
        ends of locks that are nothing but line."""
        self.q = q
        u = self.u = q["u"]
        self.iris, self.chin = q["iris"], q["chin"]
        low = reach = 0
        for v in q["views"]:
            r, c = np.nonzero(v["mask"] | v["line"] if lined else v["mask"])
            low = max(low, (r.max() + 1) * v["k"])
            reach = max(reach, np.abs((c + .5) * v["k"] - v["zero"]).max())
        self.W = W = int(reach + .5 * u)
        self.R = R = int(max(low + .3 * u, self.chin + .1 * u + 1))      # down to the chin, however short the hair
        y, x = np.mgrid[:R, :2 * W] + .5
        self.y, self.x = y, x - W
        self.mask, self.cover, self.on, self.pic, self.worn = {}, {}, {}, {}, {}
        self.skinny, self.plain, self.over, self.line = {}, {}, {}, {}
        self.bulk = {}              # what the shell of the hair covers above the eyes, once it is known
        for v in q["views"]:
            k = v["name"]
            col, row = (self.x * v["sign"] + v["zero"]) / v["k"] - .5, y / v["k"] - .5
            inside = (col > -.5) & (col < v["on"].shape[1] - .5)
            get = lambda a: (bilinear(a.astype(float), row, col) > .5) & inside
            self.mask[k], self.worn[k], self.on[k] = get(v["mask"]), get(v["cover"]), get(v["on"])
            self.line[k] = get(v["line"]) if lined else np.zeros((R, 2 * W), bool)
            self.mask[k], self.worn[k] = self.mask[k] | self.line[k], self.worn[k] & ~self.line[k]
            self.pic[k] = bilinear(v["a"], row, col)
        self.cut_body()
        for k in self.mask:
            self.clean(k)
        self.trails()
        for k in self.mask:
            self.shaded_hair(k)
        self.no_collar()
        self.no_arm()
        self.no_sleeve()
        for k in self.mask:
            self.shaded_skin(k)
            if k == "back":
                self.no_cloth(k)
            self.under_locks(k)
        self.unsure = {**self.worn, "front": self.worn["front"] | self.behind_neck()}
        for k, m in self.mask.items():          # thin lines on the clothes are seams and hems
            thin = m & ~opened(m, .05 * u) & np.isfinite(self.depth[k]) & (np.arange(R)[:, None] > self.chin + .05 * u)
            self.mask[k] = m = drop(m & ~thin, (.08 * u) ** 2)
            self.plain[k] = self.plain[k] & m
        self.ears()
        for k, line in self.line.items():       # what hair_mask is sure of, whatever the steps above took from it
            if not line.any():
                continue
            whole = closed(self.mask[k] | line, max(1.5, .04 * u)) & self.on[k]
            line = line | whole & (away(~line, .1 * u) < .1 * u) & ~self.skinny[k]
            self.mask[k] = self.mask[k] | line
            for what in (self.worn, self.cover, self.over):
                what[k] = what[k] & ~line

    def cut_body(self):
        """The bare body without its arms (`tris`), its head without the ears (`bald`), and how deep the
        views see it (`depth`, `skulls`)."""
        q, u = self.q, self.u
        p, t, s = q["body"], q["tris"], q["data"]["points"]["shoulder"]
        self.body = p
        beside = 1.05 * abs(s["right"][0] - s["left"][0]) / 2
        arm = np.abs(p[:, 0]) > np.interp(p[:, 1], [q["rows"]["shoulder"] - .3 * u, q["rows"]["shoulder"]], [9e9, beside])
        self.tris = t[~arm[t].any(1)]
        ear = ((np.abs(p[:, 0]) > q["ear"]["top"][0] * .98) & (p[:, 1] < self.chin)
               & (p[:, 1] > min(q["ear"]["top"][1], q["ear"]["outer"][1]) - .1 * u))
        self.bald = t[~arm[t].any(1) & ~ear[t].any(1)]
        self.depth, self.skulls = self.deep(self.tris), self.deep(self.bald)

    def deep(self, t):
        """How near the views see some triangles of the body; -inf beside them."""
        p, s, W = self.body, (self.R, 2 * self.W), self.W
        half = t[(p[t][:, :, 0] > -1e-6).all(1)]
        return {"front": nearest_surface(p[:, 0] + W, p[:, 1], p[:, 2], t, s),
                "back": nearest_surface(p[:, 0] + W, p[:, 1], -p[:, 2], t, s),
                "side": nearest_surface(p[:, 2] + W, p[:, 1], np.abs(p[:, 0]), half, s)}

    def marked(self, key, slot):
        """A point of the character (slot: left, right or side): across, or how far ahead, and its row."""
        data, name = self.q["data"], "side" if slot == "side" else "front"
        (x, y), at, v = data["points"][key][slot], data["views"][name], next(v for v in self.q["views"] if v["name"] == name)
        return (x - at["zero"]) * at.get("facing", 1) * v["k"], (y - v["top"]) * v["k"]

    def eyes(self):
        """The eyes with their lashes, as ovals in the front and the side view: middle and half size."""
        out, u = {"front": [], "side": []}, self.u
        for s in self.q["data"]["points"]["eye_outer"]:
            (a, _), (b, _), (_, y0), (_, y1) = (self.marked(k, s) for k in ("eye_outer", "eye_inner", "eye_top", "eye_bottom"))
            out["side" if s == "side" else "front"].append(((a + b) / 2, (y0 + y1) / 2, abs(a - b) / 2 * 1.3 + .06 * u,
                                                            (y1 - y0) / 2 * 1.25 + .05 * u))
        return out

    def clean(self, k):
        """Eyes and lashes are no hair and nothing worn, nor are things that lie on the skin; thin dark lines
        along the hair are its own outline."""
        q, u, x, y = self.q, self.u, self.x, self.y
        m, w = self.mask[k], self.worn[k]
        self.skinny[k] = skin = tone(self.pic[k], q["skin"], self.on[k]) < .13
        if k != "side":
            w = w | w[:, ::-1] & self.on[k] & ~m & ~skin & (y < self.chin)
        if k != "back":
            for cx, cy, rx, ry in self.eyes()[k]:
                # Hair that crosses an eye comes in as wide as it is; an iris hangs on the hair by a lash at most
                e = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1
                lab = labels(opened(m, .06 * u) & e)
                n = np.bincount(lab.ravel())
                good = (np.bincount(lab.ravel(), (e & (away(e, 4) < 3.5)).ravel(), len(n)) / 3) ** 2 > .4 * n
                good[0] = False
                m = m & (~e | (away(~good[lab], .12 * u) < .1 * u))
                w = w & ~e
            face = np.abs(x) < .97 * u if k == "front" else x > q["ear_z"] + .3 * u
            face = face & (y > self.iris - .5 * u) & (y < self.chin)
            lab = labels(m)
            n = np.bincount(lab.ravel())
            bad = np.bincount(lab.ravel(), face.ravel(), len(n)) > .8 * n
            bad[0] = False
            m, w = m & ~bad[lab], w & ~face
        w = w & ((y < self.chin + .15 * u) | (x < q["ear_z"] - .3 * u) & (k == "side") | (k == "back"))
        # What lies on the skin more than on the hair is no part of the hair: a jewel on the forehead, an earring
        lab = labels(w)
        n, r = lab.max() + 1, max(2, round(.05 * u))
        by = [np.zeros(n), np.zeros(n)]
        for dy, dx in ((r, 0), (-r, 0), (0, r), (0, -r)):
            for c, what in enumerate((m, skin & ~m)):
                by[c] += np.bincount(lab.ravel(), (np.roll(what, (dy, dx), (0, 1)) & (lab > 0)).ravel(), n)
        off = by[1] > by[0]
        off[0] = False
        w = w & ~off[lab]
        big = drop(opened(w, .08 * u), (.35 * u) ** 2)
        rim = m & ~opened(m, .07 * u) & (away(~big, .2 * u) < .16 * u) & (y < self.chin)
        m, w = m & ~rim, w | rim
        thick = opened(w, .08 * u)
        lines = w & ~rim & ~thick & (away(~thick, .16 * u) > .14 * u)
        if k == "back":         # from behind nothing shows through the hair
            m = m | without_holes(m) & self.on[k] & ~w
        self.plain[k] = m & ~lines & ~self.line[k]
        self.mask[k] = m = m | lines & (away(~m, .1 * u) < .09 * u)
        self.worn[k] = w & ~m
        self.cover[k] = c = opened(self.worn[k], max(1.5, .07 * u))
        self.over[k] = away(~closed(c, .16 * u), .1 * u) < .08 * u

    def shaded_hair(self, k):
        """Hair in the shade is no thing worn: it has the hair's hue, lies on the head and touches hair."""
        u, m, w = self.u, self.mask[k], self.worn[k]
        at = w & np.isfinite(self.skulls[k]) & (self.y < self.chin + .3 * u) & ~self.skinny[k]
        if at.sum() < (.1 * u) ** 2 or not m.any():
            return
        f = feature(soft(self.pic[k], .04 * u))         # a compressed picture is noisy in the dark
        h = f[m & self.plain[k]] if (m & self.plain[k]).any() else f[m]
        h = h[np.random.default_rng(0).choice(len(h), min(300, len(h)), replace=False)]
        d = np.sqrt(((f[at][:, None, :2] - h[None, :, :2]) ** 2).sum(-1)).min(1)
        dark = np.zeros_like(m)
        dark[at] = (d < .12) & (f[at][:, 2] < np.median(h[:, 2]) + .1)
        dark = opened(closed(dark, .04 * u) & at, .04 * u)
        dark = joined(dark | m, m) & dark & (away(~joined(dark, away(~m, 3) < 2.5), 2) < 9)
        if dark.sum() > (.12 * u) ** 2:
            dark = joined(dark, dark & (away(~m, 4) < 3.5))
            self.mask[k], self.worn[k] = m | dark, w & ~dark
            self.cover[k], self.plain[k] = self.cover[k] & ~dark, self.plain[k] | dark

    def behind_neck(self):
        """Beside the neck the front view may see hair that hangs behind it, too dark to know by its colour: where
        the back view has hair and the front view neither skin nor body."""
        if "back" not in self.mask:
            return False
        return (self.mask["back"] & self.on["front"] & ~self.mask["front"] & ~self.skinny["front"]
                & ~np.isfinite(self.depth["front"]) & (self.y > self.iris))

    def no_collar(self):
        """Below the chin nothing lies on the middle of the neck alone: a collar or a jewel."""
        u, x, y, m = self.u, self.x, self.y, self.mask["front"]
        d = np.isfinite(self.depth["front"])
        row = d[min(int(self.chin + .3 * u), self.R - 1)]
        half = max(np.abs(x[0][row]).max(), .2 * u) if row.any() else .4 * u
        neck = d & (np.abs(x) < half + .03 * u) & (y > self.chin + .02 * u) & (y < self.q["rows"]["shoulder"] + .3 * u)
        lab = labels(m & neck)
        n = np.bincount(lab.ravel())
        link = np.bincount(lab.ravel(), (neck & (away(~(m & ~neck), 3) < 1.5)).ravel(), len(n))
        bad = link ** 2 < .5 * n
        bad[0] = False
        self.mask["front"] = m & ~bad[lab]

    def no_arm(self):
        """Arms held out level stand before everything the side view would show there."""
        p, u = self.q["data"]["points"], self.u
        a, b = p["shoulder"], p["wrist"]
        if max(abs(b[s][1] - a[s][1]) / max(abs(b[s][0] - a[s][0]), 1) for s in ("left", "right")) > .3:
            return
        z, row = self.marked("shoulder", "side")[0], self.q["rows"]["shoulder"] + .1 * u
        disc = (self.x - z) ** 2 + (self.y - row) ** 2 < (.62 * u) ** 2
        self.worn["side"] = self.worn["side"] | self.mask["side"] & disc
        self.mask["side"] = self.mask["side"] & ~disc

    def no_sleeve(self):
        """What the side view shows in front of the neck below the chin has colours the front view has there
        too; else it is a sleeve or a collar, which may hide hair."""
        u, y, m = self.u, self.y, self.mask["side"]
        low = (y > self.chin + .1 * u) & (self.x > self.q["ear_z"] - .1 * u) & m
        f = self.pic["front"][self.mask["front"] & (y > self.chin - .3 * u)]
        if not low.any() or not len(f):
            return
        f = feature(f)
        c = f[np.random.default_rng(0).choice(len(f), min(150, len(f)), replace=False)]
        bad = opened(closed(low & (tone(self.pic["side"], c, low) > .1), .05 * u), .08 * u)
        lab = labels(m & ~bad)
        n = np.bincount(lab.ravel())
        n[0] = 0
        good = (n > (.25 * u) ** 2)[lab]
        self.worn["side"] = self.worn["side"] | m & ~good
        self.mask["side"] = good

    def shaded_skin(self, k):
        """Skin in the shade of the jaw or of a lock is nothing worn: darker than the skin, a little redder."""
        u, y = self.u, self.y
        c = self.pic[k][self.skinny[k] & (y > self.iris) & (y < self.chin)]
        if k == "back" or len(c) < (.2 * u) ** 2:
            return
        r = np.maximum(soft(self.pic[k], .7), 1) / np.median(c, 0)
        g, b = r[..., 1] / r[..., 0], r[..., 2] / r[..., 0]
        shade = (self.worn[k] & np.isfinite(self.skulls[k]) & (y > self.iris) & (r[..., 0] > .55) & (r[..., 0] < 1.02)
                 & (g > .6) & (g < 1.03) & (b > .55) & (b < 1.12) & (np.abs(g - b) < .16))
        shade = opened(shade, .04 * u)
        shade = grown(joined(shade, shade & grown(self.skinny[k], .12 * u)), .05 * u) & self.worn[k]
        self.skinny[k] = self.skinny[k] | shade
        self.worn[k], self.cover[k] = self.worn[k] & ~shade, self.cover[k] & ~shade

    def no_cloth(self, k, calm=.07, edge=.14):
        """Below the head, what goes on without an edge from the clothes into the hair is cloth of the hair's own
        colour, if a sharp edge parts it from the hair above and no hair is below. calm: how much the light may change
        from one pixel to the next within a piece, edge: how much it does at the edge, as logarithms."""
        u, m = self.u, self.mask[k]
        c = np.pad(np.log(np.maximum(soft(self.pic[k], .5), 4)), ((1, 1), (1, 1), (0, 0)), "edge")
        change = np.max([np.abs(c[1:-1, 1:-1] - np.roll(c, d, (0, 1))[1:-1, 1:-1]).max(-1) for d in AROUND[:4]], 0)
        inside = away(np.pad(self.on[k], ((0, 6), (0, 0)), "edge"), 5)[:-6] > 2.5
        flat = inside & (self.y > self.chin - .3 * u) & (change < calm)
        start = flat & ~m & (away(~m, .5 * u) < .4 * u) & (away(~self.skinny[k], 4) > 2.5)
        lab = labels(drop(grown(joined(flat, start) & m, 2.2) & m, (.1 * u) ** 2))
        for i in range(1, lab.max() + 1):
            spot = lab == i
            rest = m & ~spot
            side = rest & (away(~spot, 3) < 1.5)
            strong = np.max([np.roll(change, (dy, dx), (0, 1)) for dy in range(-3, 4) for dx in range(-3, 4)], 0)
            under = np.cumsum(rest[::-1], 0)[::-1] > 0
            if (spot.sum() < u * u and side.any() and np.median(strong[side]) > edge
                    and (under & spot).sum() < .3 * spot.sum()):
                m = rest
        self.worn[k] = self.worn[k] | self.mask[k] & ~m
        self.mask[k], self.plain[k] = m, self.plain[k] & m

    def under_locks(self, k, share=.3, deep=.25, thick=.05, wide=.2):
        """Skin in the shade of a lock's end is no hair, dark as it may be: its hue lies on the way from the hair's
        beside it to the skin's, or it gets darker and darker from the skin up to a step back to the light of the lock;
        before the ears only its hue tells, and an ear may stand alone.
        share: how far on that way its hue is; deep, thick: how far in from the edge of the hair it reaches at most and
        at least, wide: how far around the hair's hue is asked, in units."""
        u, m, on, thick = self.u, self.mask[k], self.on[k], max(thick * self.u, 2.5)
        skin = self.skinny[k] & ~m & (away(~m, .5 * u) < .4 * u)
        if skin.sum() < (.08 * u) ** 2 or not m.any():
            return
        c = soft(self.pic[k], .5)
        f, y = feature(c), soft(np.log(np.maximum(c @ LUMA, 1.)), .5)
        inner, outer, open_ = away(m, deep * u + 1), away(~m, 3), away(on, 5) < 3.5       # open_: with what is mixed with it
        sure = m & (inner > max(2.5, .06 * u))
        w = soft(sure.astype(float), wide * u)
        hue = np.stack([soft(np.where(sure, f[..., i], 0), wide * u) for i in (0, 1)], -1) / np.maximum(w, 1e-6)[..., None]
        way, g = np.median(f[skin], 0)[:2] - hue, f[..., :2] - hue
        l = np.maximum((way ** 2).sum(-1), 1e-9)
        t = (g * way).sum(-1) / l
        off = np.sqrt(((g - t[..., None] * way) ** 2).sum(-1) / l) / np.maximum(t, .05)     # light on the hair has another hue
        t = np.where((off < .4) & (l > .25) & (w > 1e-3), t * clearness(c), 0)
        ear = {a: np.abs(p) for a, p in self.q["ear"].items()}
        beside = ~m & ~open_ & (outer < 2.5) & (away(~self.skinny[k], 4) < 3.5)
        shade = m & (inner <= deep * u) & (t > share) & ~open_ & ((k != "back") | (self.y > ear["top"][1] - .15 * u))
        at_ear = ((self.y > ear["top"][1] - .15 * u) & (self.y < ear["bottom"][1] + .15 * u)
                  & (np.abs(self.x) > .85 * min(ear["top"][0], ear["bottom"][0])) & (k != "side"))
        shade = joined(shade | beside, beside) & shade | drop(opened(shade & at_ear, .06 * u), (.2 * u) ** 2)
        core = shade & (inner >= thick) & (away(shade | beside | ~m, 3) > 1.2)
        go = joined(shade & (away(~core, thick + 2) <= thick + .5), core)
        start = np.argwhere(self.skinny[k] & beside & (outer < 1.5) | shade & (away(~m | shade, 3) < 1.5))
        got = downhill(y, m, m & (t < .6 * share) & (inner > 1.5), start, round(deep * u), .7 / u, 9 / u, thick)
        more = go                               # and the darkest part, right under the lock
        for _ in range(max(1, round(.035 * u))):
            near = np.any([np.roll(more, d, (0, 1)) & (np.roll(y, d, (0, 1)) > y + .02) for d in AROUND], 0)
            more = near & m & ~go
            go = go | more
        go = closed(go | got | ~m & on, 1.5) & m & (away(~(go | got), 3) < 2.5)
        go = drop(opened(go | ~m, 1.) & go, max(4, (.06 * u) ** 2))
        lab, r, small = labels(go), int(.5 * u), (.1 * u) ** 2
        for i in range(1, lab.max() + 1):
            spot = lab == i
            own, (ys, xs) = spot & (t > .1), np.nonzero(spot)
            fore = k == "front" or k == "side" and xs.mean() + .5 - self.W > self.q["ear_z"] and ys.mean() < self.chin
            if (own.sum() < (.6 if fore else .4) * spot.sum() or np.median(off[own]) > .17
                    or fore and np.median(t[spot]) < share):
                continue
            # Crumbs that hung on it go, too; with more than that on it, it is no shade
            box = np.s_[max(ys.min() - r, 0):ys.max() + r, max(xs.min() - r, 0):xs.max() + r]
            rest = labels(m[box] & ~spot[box])
            n = np.bincount(rest.ravel(), minlength=2)
            touch = np.unique(rest[(away(~spot[box], 3) < 1.5) & (rest > 0)])
            loose = [j for j in touch if j != touch[n[touch].argmax()]]
            if any(n[j] > small for j in loose):
                continue
            spot[box] |= np.isin(rest, loose)
            m = m & ~spot
            self.skinny[k] = self.skinny[k] | spot
        self.mask[k], self.plain[k] = m, self.plain[k] & m

    def trails(self):
        """Locks and braids that hang before the body, followed down over the clothes by their own colours as
        long as they stay narrow."""
        u, W, row, column = self.u, self.W, np.arange(self.R)[:, None], np.arange(2 * self.W)
        y0 = int(self.chin + .35 * u)
        if y0 + u > self.R:
            return
        for k in ("front", "side"):
            m, f = self.mask[k], feature(self.pic[k])
            new = np.zeros_like(m)
            for a, b in zip(*spans(m[y0] & (column + .5 - W > (self.q["ear_z"] - .25 * u if k == "side" else -9e9)))):
                if not .06 * u < b - a < .9 * u:
                    continue
                there = (column >= a) & (column < b)
                part = m & (row >= y0)
                part[y0] &= there
                part = joined(part, there & (row == y0))
                rows = np.nonzero(part.any(1))[0]
                e = rows[-1]
                last = part & (row > e - .7 * u)
                most = 1.4 * np.percentile([r.sum() for r in last[rows[rows > e - .7 * u]]], 85)
                c = f[last]
                c = c[np.random.default_rng(0).choice(len(c), min(250, len(c)), replace=False)]
                xs = np.nonzero(last.any(0))[0]
                x0, x1 = max(int(xs[0] - .7 * u), 0), min(int(xs[-1] + .7 * u), 2 * W)
                box = np.s_[e - int(.1 * u):min(e + int(3.2 * u), self.R), x0:x1]
                d = f[box][:, :, None] - c[None, None]
                tells = clearness(self.pic[k][box])[..., None]
                like = np.sqrt((d[..., :2] ** 2).sum(-1) * tells ** 2 + (.35 * d[..., 2]) ** 2).min(-1)
                ok = (like < .2) & ~self.skinny[k][box] & self.on[k][box]
                ok = closed(ok, .05 * u) & self.on[k][box]
                got = self.down(ok, part[e - 1, x0:x1] | part[max(e - int(.08 * u), y0):e + 1, x0:x1].any(0), most)
                beside = (away(~got, .4 * u) < .35 * u) & (away(~got, .4 * u) > .1 * u) & self.on[k][box]
                beside[:int(.2 * u)] = False
                r = np.nonzero(got.any(1))[0]
                if len(r) and r[-1] >= .3 * u and not ok[beside].mean() > .3:
                    new[box] |= opened(got, .03 * u)
            if new.any():
                new &= ~m
                self.mask[k] = m = drop(closed(m | new, .04 * u) & self.on[k], (.1 * u) ** 2)
                self.plain[k] |= new & m
                for what in (self.worn, self.cover, self.over):
                    what[k] &= ~m

    def down(self, ok, now, most):
        """The pixels of ok that go on below the places `now` of its first line, no wider than `most`. Where a lock
        has run out into a point nothing wide goes on."""
        u, got, miss, thin = self.u, np.zeros_like(ok), 0, 0
        for i in range(len(ok)):
            near = np.convolve(now, np.ones(2 * int(.05 * u) + 3), "same") > 0
            hit = [(a, b) for a, b in zip(*spans(ok[i])) if near[a:b].any()]
            if not hit:
                miss += 1
                if miss > .12 * u:
                    break
                continue
            a, b = min(a for a, _ in hit), max(b for _, b in hit)
            if b - a > most:
                miss += 1
                continue
            if thin > (.15 if b - a > .2 * u else .3) * u:
                break
            miss, thin = 0, thin + 1 if b - a < .1 * u else 0
            got[i, a:b] = ok[i, a:b]
            now = np.zeros(len(now), bool)
            now[a:b] = True
        return got

    def may(self, k):
        """Where hair is seen, or may lie under what is worn: on the head, or right beside hair."""
        m, w, u = self.mask[k], self.worn[k], self.u
        on_head = np.isfinite(self.skulls[k]) & (np.arange(self.R)[:, None] < self.q["ear"]["bottom"][1])
        return m | w & (on_head | (away(~m, .2 * u) < .12 * u) | closed(m, .3 * u) | self.bulk.get(k, False))

    def ear_of(self, k):
        """The pixels of a view where the body's ear stands out from the head."""
        d, bare, u, y = self.depth[k], self.skulls[k], self.u, np.arange(self.R)[:, None]
        ear, ok = np.isfinite(d), np.isfinite(bare)
        if k == "side":
            ahead = np.arange(2 * self.W)[None] + .5 - self.W
            ear &= (d > filled_depth(np.where(ok, bare, -np.inf)) + .07 * u) & (ahead < self.q["ear_z"] + .25 * u)
        else:
            ear &= ~ok
        top = min(self.q["ear"]["top"][1], self.q["ear"]["outer"][1]) - .3 * u
        ear &= (y > top) & (y < self.q["ear"]["bottom"][1] + .15 * u)
        return drop(opened(ear, max(1., .02 * u)), (.12 * u) ** 2)

    def ears(self):
        """A picture may show the ear at another height than the body has it (its own views do not agree): then
        that part of the picture goes to the body's ear."""
        u, W, y, x = self.u, self.W, np.arange(self.R)[:, None], np.arange(2 * self.W)[None] + .5 - self.W
        for k in self.mask:
            ear, m = self.ear_of(k), self.mask[k]
            if ear.sum() < (.15 * u) ** 2:
                continue
            skin = (self.skinny[k] | ~self.worn[k]) & ~m & self.on[k] & (y < self.chin)
            # Skin where the ear is, no skin above it and at its outer side: the place where the picture fits that best
            ys, xs = np.nonzero(ear)
            out = np.abs(x) > np.abs(xs + .5 - W).mean() if k != "side" else x < (xs + .5 - W).mean()
            ring = grown(ear, int(.16 * u)) & ~ear & ((y < ys.min() + .1 * u) | out & (y < ys.max()))
            places, shown = (np.argwhere(ear), np.argwhere(ring)), skin.astype(float)
            down = np.arange(-.55, .56, .05) * u
            best, still = None, None
            for dy in down:
                for dx in (0,) if k != "side" else np.arange(-.25, .26, .05) * u:
                    a, b = (shown[np.clip((q[:, 0] + dy).round().astype(int), 0, self.R - 1),
                                  np.clip((q[:, 1] + dx).round().astype(int), 0, 2 * W - 1)].mean() for q in places)
                    s = a - .8 * b - .12 * np.hypot(dx, dy) / u
                    if best is None or s > best[0]:
                        best = s, dy, dx, a
                    if dy == min(down, key=abs) and abs(dx) < 1e-6:
                        still = s
            s, dy, dx, a = best
            sure = a > .3 and s > still + .12               # a lock may hang over some of the ear
            go = sure and np.hypot(dx, dy) > .08 * u
            dy, dx = int(round(dy)), int(round(dx))
            new = grown(ear, .05 * u) if go else np.zeros_like(ear)
            old = np.roll(grown(ear, .1 * u), (dy, dx), (0, 1)) if go else new
            # What is skin in the picture and none on the body turns into what lies nearest to it
            true = self.skinny[k] & skin | skin & grown(old | ear, .3 * u) & (sure or a > .45)
            beside = (k != "side") | (x < xs.max() + .5 - W) & (y < np.median(ys))
            stray = true & (~np.isfinite(self.depth[k]) | old & beside) & ~new & (y > self.iris - 1.2 * u)
            near = nearest_of(~true, stray)
            for what in (self.mask, self.worn, self.cover, self.over, self.on):
                piece, q = np.roll(what[k], (-dy, -dx), (0, 1)), what[k].copy()
                q[stray] = what[k].ravel()[near[stray]]
                what[k] = np.where(new, piece, q)
            self.skinny[k] = np.where(new, np.roll(self.skinny[k], (-dy, -dx), (0, 1)), self.skinny[k] & ~stray)
            self.plain[k] = self.plain[k] & ~new & ~stray & self.mask[k]


class Parts:
    """The hair parted into a tail that hangs down behind (`tail`, for every view; `root`: the row where it
    leaves the head, or None; `bun`: what of it stands out behind the head) and the rest, whose outline without
    small locks is `bulk`."""
    def __init__(self, V):
        self.V, u = V, V.u
        self.u, self.x, self.y = u, V.x, V.y
        self.head = {k: np.isfinite(V.skulls[k]) & (V.y < V.chin + .35 * u) for k in V.mask}
        self.tail = self.find_tail()
        self.bulk = {}
        for k, m in V.mask.items():
            h = m & ~self.tail[k] | self.head[k]
            self.bulk[k] = opened(closed(h | V.cover[k] & closed(h, .4 * u) & ~self.tail[k], .08 * u), .32 * u)

    def find_tail(self):
        """Hair that hangs down behind the neck in the side view; followed up to where it leaves the head."""
        V, u, x, m, head = self.V, self.u, self.x, self.V.mask["side"], self.head["side"]
        out = {k: np.zeros_like(q) for k, q in V.mask.items()}
        self.root, self.bun = None, np.zeros_like(m)
        low = np.nonzero((m & (x < V.q["ear_z"])).any(1))[0]
        if not len(low):
            return out
        back, r = np.full(V.R, np.nan), np.nonzero(head.any(1))[0]          # the back of the head in every row
        back[r] = [np.nonzero(head[i])[0][0] - V.W for i in r]
        back = np.where(np.isnan(back), np.nanmin(back[int(V.chin):int(V.chin + .35 * u)]) if len(r) else 0, back)
        knob = self.bun = self.knob(m, back)
        if low.max() < V.chin + TAIL * u:
            out["side"] = knob
            return out
        # What is behind the neck, row by row upwards, until it runs into the head
        y = int(V.chin + .6 * u)
        start = m[y] & (x[y] < back[int(V.chin + .2 * u)] + .45 * u)
        part = np.zeros_like(m)
        part[y:] = m[y:] & (x[y:] < V.q["ear_z"] - .1 * u)
        row = lambda line, y: np.pad(line[None], ((y, V.R - y - 1), (0, 0)))
        part = joined(part, row(start, y)) if start.any() else np.zeros_like(m)
        if not part.any():
            return out
        now = part[y]
        while y > 0:
            hit = [(a, b) for a, b in zip(*spans(m[y - 1])) if now[a:b].any()]
            if not hit:
                break
            new = np.zeros_like(now)
            for a, b in hit:
                new[a:b] = True
            if y - 1 < V.chin + .3 * u and np.nonzero(new)[0].max() - V.W > back[y - 1] + .12 * u:
                break
            y -= 1
            part[y] = now = new
        self.root = y
        spine = np.array([np.nonzero(q)[0][0] - V.W if q.any() else 9e9 for q in np.isfinite(V.depth["side"])])
        spine[:int(V.chin + .4 * u)] = 9e9
        part &= x < spine[:, None] + .15 * u
        part = joined(part, row(part[y], y))
        if y < V.chin - .6 * u:         # a pony tail: with the knot above its root
            free = m & ~V.cover["side"] & ~grown(head, .2 * u) & (x < V.q["ear_z"])
            out["side"] = joined(free | part, part) | part
            if "back" in V.mask:
                out["back"] = V.mask["back"] & (self.y > y)
            return out
        # Above it: patches parted from the head by a band or a gap
        rest = m & ~part
        rest[y:] = False
        lab = labels(rest & (away(rest, 3) > max(1, .03 * u)))
        n = np.bincount(lab.ravel())
        skull = np.bincount(lab.ravel(), head.ravel(), len(n))
        far = np.bincount(lab.ravel(), ((x < back[:, None] - .1 * u) & (x < 0)).ravel(), len(n))
        good = (n > (.4 * u) ** 2) & (skull < .1 * n) & (far > .8 * n)
        good[0] = False
        self.nape = part
        out["side"] = part | grown(good[lab], .06 * u) & rest if good.any() else part | knob & rest
        if "back" in V.mask:
            out["back"] = V.mask["back"] & (self.y > self.root) & (self.y > V.chin - .2 * u)
        return out


    def knob(self, m, back, far=.35, area=.12):
        """A bun: hair m of the side view that stands out behind the head, above the eyes, much farther than the hair
        below it."""
        V, u, x, none = self.V, self.u, self.x, np.zeros_like(m)
        rows = np.arange(V.R)
        first = np.where(m.any(1), m.argmax(1) - V.W + .5, np.nan)
        on = (rows > V.iris - .3 * u) & (rows < V.chin) & ~np.isnan(first)
        if on.sum() < .3 * u:
            return none
        thick = max(float(np.median((back - first)[on])), 0)
        out = m & (x < (back - thick - .08 * u)[:, None]) & (rows < V.iris)[:, None]
        lab = labels(opened(out, .08 * u))
        n = np.bincount(lab.ravel())
        n[0] = 0
        if n.max() < area * u * u:
            return none
        spot = lab == n.argmax()
        r, stands = np.nonzero(spot.any(1))[0], ((back - thick)[:, None] - x)[spot].max()
        if stands < far * u or r[-1] - r[0] > 1.6 * stands + .3 * u or r[-1] > V.iris - .1 * u:
            return none                     # a wide bulge is the back of the hair itself
        return m & grown(spot, .1 * u)


def downhill(y, m, wall, start, far, least, most, long, step=.15):
    """The places of m on the ways from `start` (rows and columns) on which y falls from pixel to pixel, by at least
    `least` and at most `most`, until it rises by `step` to a place of `wall`; those of no more than `far` pixels and
    no less than `long`."""
    end, p, trail = np.array(y.shape) - 1, start, [start]
    at = lambda a, q: a[q[:, 0], q[:, 1]]
    for _ in range(far):
        best, to = np.full(len(p), least), p
        for d in AROUND:
            q = np.clip(p + d, 0, end)
            fall = (at(y, p) - at(y, q)) / np.hypot(*d)
            ok = at(m, q) & (fall > best) & (fall < most) & (((q - start) ** 2).sum(1) > ((p - start) ** 2).sum(1))
            best, to = np.where(ok, fall, best), np.where(ok[:, None], q, to)
        if (to == p).all():
            break
        p = to
        trail.append(p)
    way = (p - start).astype(float)
    l, up, go = np.maximum(np.hypot(*way.T), 1e-9), np.full(len(p), -9.), np.zeros_like(m)
    for j in range(1, 5):
        q = np.clip((p + way / l[:, None] * j).round().astype(int), 0, end)
        up = np.maximum(up, np.where(at(wall, q), at(y, q) - at(y, p), -9))
    good = (l >= long) & (up > step)
    for q in trail:
        go[q[good, 0], q[good, 1]] = True
    return go & m


def lay(y, v, ok, s=0):
    """Fills what is not known in a line of numbers, and evens it out."""
    v = np.interp(y, y[ok], v[ok]) if ok.any() else v
    return blur(v[:, None], s, 0)[:, 0] if s > 0 else v


def slide(v, r, f):
    """The largest or the smallest number (f) within r places of each one of a line."""
    return f(np.lib.stride_tricks.sliding_window_view(np.pad(v, r, "edge"), 2 * r + 1), axis=1)


def deeper(V, least=.05):
    """Whether the bald head reaches farther back than the hair of the side view in most rows above the eyes."""
    if "side" not in V.mask:
        return False
    hair, head = V.mask["side"], np.isfinite(V.skulls["side"])
    rows = np.nonzero(hair.any(1) & head.any(1) & (np.arange(V.R) < V.iris))[0]
    return bool(len(rows)) and np.median(hair[rows].argmax(1) - head[rows].argmax(1)) > least * V.u


def covering(V, thick=.09, least=.04):
    """The views V with the hair behind the head, and beside it above the ears, drawn as far out as covers the bald head;
    V itself where it does. The head comes from the style's base mesh and may be a little larger than the hair of the
    picture there."""
    u, out = V.u, None
    for k, way in (("side", 1), ("front", 1), ("front", -1), ("back", 1), ("back", -1)):
        if k not in V.mask:
            continue
        now = out or V
        m, on, skull = (a[:, ::way] for a in (now.mask[k], now.on[k], np.isfinite(V.skulls[k])))
        edge = lambda a: np.where(a.any(1), a.argmax(1), 9999)
        hair, head = edge(m), edge(skull)
        rows = (hair < 9999) & (head < 9999) & (hair <= edge(on) + .06 * u)         # hair is what lies farthest out
        if k != "side":
            rows &= np.arange(V.R) < V.q["ear"]["top"][1]
        rows = np.nonzero(rows)[0]
        if not len(rows) or (hair[rows] - head[rows]).max() < least * u:
            continue
        new = np.interp(np.arange(V.R), rows, np.minimum(head[rows] - thick * u, hair[rows]))
        new = np.minimum(blur(new[:, None], .08 * u, 0)[:, 0], new)
        x, more = np.arange(m.shape[1])[None], np.zeros_like(m)
        more[rows] = ((x >= new[:, None]) & (x < hair[:, None] + 1))[rows]
        if out is None:
            out = copy.copy(V)
            out.mask, out.on = dict(V.mask), dict(V.on)
        out.mask[k], out.on[k] = (m | more)[:, ::way], (on | more)[:, ::way]
    return out or V


class Shell:
    """The hair without its tail as a pile of rounded sections, one for each of `rows`: their middle (xc, zm)
    and how far they reach to the sides (hx), ahead (hf) and back (hb)."""
    def __init__(self, P):
        self.P, V = P, P.V
        self.V, u, W = V, V.u, V.W
        self.u = u
        hair = self.hair = {k: V.mask[k] & ~P.tail[k] for k in V.mask}
        c = np.nonzero(P.head["side"] & (P.y < V.iris))[1]
        zc = (c.min() + c.max() + 1) / 2 - W
        self.yc = yc = V.iris - .35 * u
        self.top0 = np.nonzero((P.bulk["side"] & hair["side"]).sum(1) > .15 * u)[0][0]
        curves = self.curves = {k: self.above(k, zc if k == "side" else 0.) for k in hair}
        top = (float(curves["side"][1].min()) if P.root is not None and P.root < V.chin - .6 * u
               else float(np.mean([c[1].min() for c in curves.values()])))
        self.top = top = min(top, V.body[np.unique(V.bald)][:, 1].min() - .08 * u)
        low = max(np.nonzero((P.bulk[k] & hair[k]).any(1))[0][-1] for k in hair) + 1
        for k in hair:              # and the pointed locks, except at the back
            t = np.nonzero(joined(hair[k], drop(opened(hair[k], .04 * u), .03 * u * u)).any(1))[0]
            low = max(low, t[-1] + 1) if k != "back" and len(t) else low
        self.low = low = int(min(max(low + .1 * u, V.chin), V.R - 1))
        # Rows lie closer together where the head closes
        self.rows = rows = np.concatenate([yc - (yc - top) * np.cos(np.linspace(0, np.pi / 2, 40)),
                                           np.arange(yc + 1.5, low, 1.5)])
        above, s = rows <= yc, .14 * u
        right, left = (self.settle([self.reach(k, sx) for k in ("front", "back") if k in hair], s) for sx in (1, -1))
        self.hx, self.xc = np.maximum((right + left) / 2, 1e-3), (right - left) / 2
        behind, ok = self.reach("side", -1)
        behind = self.even(lay(rows, behind, ok | above), s)
        ahead, ok = self.reach("side", 1)
        self.depths(behind, ahead, (ok | above) & (rows < V.iris), above)

    def reach(self, k, sx):
        """How far the outline of a view lies out on one side in every row, and whether hair is what ends it there."""
        W, yc, rows, hair, cover = self.V.W, self.yc, self.rows, self.hair[k], self.V.cover[k]
        x, y, ok = self.curves[k]
        i = int(y.argmin())
        s = slice(i, None) if sx > 0 else slice(i, None, -1)
        row = np.maximum.accumulate(yc - (yc - y[s]) * (yc - self.top) / (yc - y.min()))
        out = np.interp(rows, row, x[s] * sx)
        good = np.interp(rows, row, ok[s].astype(float)) > .5
        for j in np.nonzero(rows > yc)[0]:
            q = int(rows[j])
            line, h, c = (m[q] if sx > 0 else m[q, ::-1] for m in (self.P.bulk[k], hair, cover))
            e = np.nonzero(line)[0]
            if not len(e):
                good[j] = False
                continue
            out[j] = e[-1] + 1 - W
            good[j] = h[max(e[-1] - 4, 0):e[-1] + 1].any() and not c[max(e[-1] - 4, 0):e[-1] + 5].any()
        return out, good

    def depths(self, behind, ahead, ok, above):
        """The sections' middle, and how deep they are. ahead: the outline before the head, known where `ok`;
        further down the locks beside the face are laid so far ahead that both views see their edges."""
        V, u, W, rows, hair, n = self.V, self.u, self.V.W, self.rows, self.hair, len(self.rows)
        last = lambda q: np.nonzero(q)[0][-1] + 1 - W
        thin = opened(hair["side"], .025 * u)
        brow = np.array([last(q) - 1 if q.any() else 9e9 for q in np.isfinite(V.depth["side"])])
        for j in np.nonzero(rows < V.chin - .3 * u)[0]:         # a fringe that hangs before the face, however thin
            q = thin[int(rows[j])]
            if q.any() and last(q) > max(brow[int(rows[j])] - .02 * u, ahead[j] if ok[j] else -9e9):
                ahead[j], ok[j] = last(q), True
        middle = ahead.copy()
        for j in np.nonzero(~ok)[0]:
            q = self.P.bulk["side"][int(rows[j])]
            middle[j] = last(q) if q.any() else 0.
        inner = np.full((2, n), np.nan)         # the inner edge of the locks beside the face
        for j, sx in enumerate((1, -1)):
            for i in np.nonzero(rows < V.chin + .3 * u)[0]:
                line = hair["front"][int(rows[i])][::sx]
                if not line[W - 2:W + 3].any() and line[W:].any():
                    inner[j, i] = np.argmax(line[W:])
        front = np.array([last(q) if q.any() else np.nan for q in hair["side"][rows.astype(int)]])
        zm = blur(np.interp(np.arange(rows[0], rows[-1] + 1), rows, (middle - behind) / 2)[:, None], .25 * u, 0)[:, 0]
        zm = zm[np.clip((rows - rows[0]).round().astype(int), 0, None)]
        t, side = np.clip((rows - rows[0]) / (.3 * u), 0, 1), self.curves["side"]
        zm = zm * t + side[0][side[1].argmin()] * (1 - t)
        known = ~np.isnan(front)
        low = np.where(rows > V.iris, np.where(known, front, np.interp(rows, rows[known], front[known])) - .15 * u, 9e9)
        low = np.maximum(low, -behind + .2 * u)
        t = np.clip((rows - V.iris) / (.3 * u), 0, 1)
        self.zm = zm = blur(np.where(low < zm, zm * (1 - t) + low * t, zm)[:, None], 2, 0)[:, 0]
        x = np.where(np.isnan(inner).all(0), np.nan, np.nansum(inner, 0) / np.maximum((~np.isnan(inner)).sum(0), 1))
        share = np.clip(x / np.maximum(self.hx, 1), 0, .97)
        through = (front - zm) / (1 - share ** ROUND) ** (1 / ROUND)
        use = ~np.isnan(through) & ~ok & (share > .2) & (share < .93) & (through > .3 * u)
        depth, end = np.where(ok, ahead - zm, through), rows[ok].max() if ok.any() else -1.
        hold = (rows > end) & (rows < end + .12 * u)
        depth[hold] = (ahead[ok][-1] if ok.any() else 0) - zm[hold]
        most = 1.15 * np.max((ahead - zm)[ok]) if ok.any() else 2 * u
        self.hf = np.clip(lay(rows, np.clip(depth, 1e-3, None), ok | use | hold), 1e-3, most)
        i = above | (rows < end + .1 * u)
        self.hf[~i] = blur(self.hf[:, None], 4, 0)[~i, 0]
        self.hb = np.maximum(behind + zm, 1e-3)

    def settle(self, got, s):
        """One line of numbers from what several views tell, evened out."""
        v, ok = np.stack([g[0] for g in got]).astype(float), np.stack([g[1] for g in got])
        ok |= ~ok.any(0) & (self.rows <= self.yc)       # hidden by something worn: as thick as the hair beside it
        v = (v * ok).sum(0) / np.maximum(ok.sum(0), 1)
        return self.even(lay(self.rows, v, ok.any(0)), s)

    def even(self, v, s):
        """Bumps and dents of a line of numbers taken off below the middle of the head, running into what lies
        above it."""
        rows, u = self.rows, self.u
        g = np.arange(rows[0], rows[-1] + 1)
        w, r = np.interp(g, rows, v), int(.3 * u)
        w = slide(slide(w, r, np.max), r, np.min)
        r = int(.2 * u)
        w = blur(slide(slide(w, r, np.min), r, np.max)[:, None], s, 0)[:, 0]
        t = np.clip((rows - self.yc) / (.5 * u) + 1, 0, 1)
        return v * (1 - t) + np.interp(rows, g, w) * t

    def above(self, k, cx):
        """The outline above the middle of the head: x, row, known, by the angle from straight up."""
        P, V, u = self.P, self.V, self.u
        phi, r = np.radians(np.arange(-100, 101, 2.5)), np.arange(.3 * u, 4 * u, .5)
        xs, ys = cx + np.sin(phi)[:, None] * r + V.W - .5, self.yc - np.cos(phi)[:, None] * r - .5
        get = lambda m: (bilinear(m.astype(float), ys, xs) > .5) & (ys > -.5) & (ys >= self.top0 - 1)
        last = lambda m: np.maximum(np.where(m.any(1), len(r) - 1 - np.argmax(m[:, ::-1], 1), 0), 0)
        b = get(without_holes(P.bulk[k]))
        b &= np.cumsum(~b, 1) < .25 * u / .5
        i, j, at = last(b), last(get(P.head[k])), np.arange(len(phi))
        near = lambda m, a, z: np.stack([m[at, np.clip(i + d, 0, len(r) - 1)] for d in range(a, z)]).any(0)
        ok = near(get(self.hair[k]), -8, 1) & ~near(get(V.cover[k]), -6, 14) & (r[i] >= r[j] - 1)
        q = r[i] / r[j]                 # how much farther out than the bald head
        q = np.clip(np.interp(phi, phi[ok], q[ok]) if ok.sum() > 3 else np.full(len(phi), 1.12), 1.02, 2.2)
        q = blur(np.maximum(slide(slide(q, 6, np.min), 6, np.max), 1.03)[:, None], 2.2, 0)[:, 0]
        out = blur((q * blur(r[j][:, None], 1.5, 0)[:, 0])[:, None], 1.2, 0)[:, 0]
        return cx + np.sin(phi) * out, self.yc - np.cos(phi) * out, ok

    def section(self, i):
        return [np.interp(i, np.arange(len(self.rows)), v) for v in (self.xc, self.hx, self.zm, self.hf, self.hb, self.rows)]

    def at(self, a, i):
        """The point at an angle (0 ahead, a quarter turn to +x) in a row (its number, may lie between two)."""
        a, i = np.broadcast_arrays(a, i)
        xc, hx, zm, hf, hb, y = self.section(i)
        s, c, p = np.sin(a), np.cos(a), 2 / ROUND
        x = xc + hx * np.sign(s) * np.abs(s) ** p
        z = zm + np.where(c > 0, hf, hb) * np.sign(c) * np.abs(c) ** p
        return np.stack([x, y, z], -1)

    def covers(self, m=73, n=90):
        """The pixels of every view that the shell covers above the eyes."""
        V, rows = self.V, np.linspace(0, np.searchsorted(self.rows, self.V.iris), n)
        p = self.at(np.linspace(-np.pi, np.pi, m)[None], rows[:, None]).reshape(-1, 3)
        g = np.arange(n * m).reshape(n, m)
        q = np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4)
        t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        return {k: np.isfinite(nearest_surface(p[:, 2 if k == "side" else 0] + V.W, p[:, 1], p[:, 1] * 0, t, (V.R, 2 * V.W)))
                for k in V.mask}
