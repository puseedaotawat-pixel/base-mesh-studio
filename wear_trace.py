"""The clothes of a character, made from its pictures: out/<id>/<id>_<outfit>.lowpoly.json.

    python wear_trace.py --character <id> [--outfit <name>]      (after facet.py and hair_trace.py)

For a character whose pictures show it dressed ("dressed" in character.json), from the front, the side and, if there
is one, the back. If a finished outfit (ready.py) explains the pictures well, it is fitted to them. Else clothes are
the body's own surface pushed out to the outline of the figure (Reach), where the pictures show no skin (Skin), cut along the border of the two (Cut) and given a thickness (Garment). Cloth that hangs
over both legs is a tube round them (Skirt). The pictures are laid on it as they see it; what none of them sees
takes the colour of the other side, or of what is beside it (Skin.fill). It goes over the hair made from the same
pictures, if they show any.

Also writes out/<id>/wear.json: how well the dressed figure covers the picture's, or that nothing is worn.
"""
import hashlib
import json
import sys

import numpy as np

from hair_paint import linear, png, screen
from hair_pixels import away, grown, joined, kmeans, near, nearest_surface
from hair_tint import SIZE, filled, laid
from pose import arm_share, hang, shoulder, triangles_of
from sheet import feature, opened, unlike, unspilled

# The game's names for what is worn (docs/character-assets.md). A skirt is no Armor_: the game would let it swing as a long one
SLOT = {"Suit": "Armor", "Top": "Armor", "Bottom": "Pants", "Skirt": "Accessory"}
OUTFIT = "clothes"  # what the outfit is called unless --outfit says otherwise
THICK = .004        # of cloth, in shares of the figure's height
LEAST = .035        # shorter edges are not divided to follow a border
FINE = .011         # on real people, whose limbs are thin and long
HANGS = .035        # cloth so far below where the legs part, in the middle between them, is a skirt
SLIT = .012         # but not if it has legs longer than this, in front and behind: those are short trousers
OTHER = .3          # how unlike the cloth between them the legs are under a skirt
CHANGE = .45        # so much of the colours changes from what is worn above to what is worn below
LITTLE = .03        # less of the body covered than this is nothing worn
SURE = .06          # what is less unlike the skin than this is skin, whatever else looks like it
BARE = .16, .05     # how unlike the face bare skin may be, and over how much that fades out. (Skin painted on a cloth does no harm, a hole in it does)
DIM = .68, .4       # skin darker than this share of the face's counts as more unlike, by so much
DEEP = .45          # on real people how much of that counts that skin is darker than the face's
BLOT = .06, 3, .2      # patches as like skin as this on cloth are painted over: so many places wide, on a cloth that has less of them than this
STRAND = .25           # the figure's edge is the hair's if the last of it is so near, as a share of how far is looked
FLESH = .008            # a patch of bare skin before a cloth is wider than twice this, of the height
WHITE = .35, .2, .8 # light cloth with less than this share of the skin's tint in it counts as more unlike a pale skin, by so much, if it is as light as that
CREAM = .6, .5          # cream cloth has less than this share of a skin's red, and more yellow than red: then the same
LIMB = .14          # SURE for their arms, legs and necks
PATCH = .08, .34    # and a spot on a limb up to this side, in shares of the height, and no more unlike it than this is skin
FACING = .75       # of an arm only what a picture looks at so squarely is repeated round it: its edges are drawn darker or with a trim
PLAINLY = .45      # a picture that looks at a place more from the side than this does not tell its colour
ROUND = .012       # so far round an arm the side view is not trusted to show the trunk
GLOVE = .4         # a hand or a foot is clothed when more than this share of it does not look like skin
PALE = .11         # and a hand when nearly all of it is more unlike it than this: a glove of a light leather
HOLE = .13         # as ISLE, for holes in the cloth that show something only nearly like skin
EDGE = .008         # so wide is the edge of a figure where the colours are not its own, in shares of the height
SHADE = .58, .9     # what a bare hand has on it is skin in the shade if it is as light as this share of the face's skin, and not more unlike it than this
ALONG = 4           # a place no picture shows looks like one at its own height rather than one so many times nearer above or below
SNUG = .0014        # so far from the fingers a glove is: more would close the gaps between them
FLARE = 1.          # a skirt does not go out faster than this on its way down
BESIDE = .006       # nothing is where a picture shows the ground, so far beside the figure (more than twice that where it is seen from its edge)
HOLDS = 3.          # how surely an edge of cloth lies on the skin beside it (an edge that a picture shows counts 1)
LOCK = .07         # how like the hair a pixel next to it is that is hair too
HEM = .008          # on real people the borders of a cloth are evened out over about so much of them, in shares of the height
CLINGS = .005       # so far off the skin a collar is where it ends on a neck, and the band round an arm
BAND = .07          # what goes round an arm and is no longer than this is a band
SLEEVE = .2         # a band is looked for so far from where the arm begins
STANDS = .012       # an armhole or a sleeve stands off the arm no more than this where it ends
TINGE = .13, .2, .25    # so near the skin's hue is a colour that has skin in it at the end of a cloth, and under the arm
SHADOW = .035, .55  # so far below the hair a neck lies in its shadow: skin that is darker than this share of the face's
ISLE = .03          # a spot of skin or cloth smaller than a square of this side, in shares of the height, is none


def without_lines(a, clear, wide):
    """The picture without the dark lines drawn in it: every place takes the lightest colour round it, then the
    darkest of those."""
    best = a.copy()
    for way in (1, -1):
        light = np.where(clear, way * best.sum(-1), -1e9)
        for _ in range(wide):
            for axis in (0, 1):
                old, was = best.copy(), light.copy()
                for step in (-1, 1):
                    l, b = np.roll(was, step, axis), np.roll(old, step, axis)
                    more = clear & (l > light)
                    light, best = np.where(more, l, light), np.where(more[..., None], b, best)
    return best


def cleaned(a, clear, wide):
    """(the picture, where it can be used). At the figure's edge the ground's colour runs into it, or it has a drawn
    line round it: there the colours are those of the places further in."""
    deep = away(clear, wide + 1)
    known, a = deep > wide, a.astype(float).copy()
    for _ in range(int(np.ceil(wide)) + 3):         # and a little over the edge
        total, many = np.zeros_like(a), np.zeros(known.shape)
        for axis in (0, 1):
            for step in (-1, 1):
                k = np.roll(known, step, axis)
                many += k
                total += np.roll(a, step, axis) * k[..., None]
        new = ~known & (many > 0)
        a[new], known = total[new] / many[new][:, None], known | new
    return a, known | (deep > 2.5)                  # what is too thin to have an inside keeps its own


def unlike_skin(c, shades):
    """How unlike bare skin colours are. White cloth is close to a pale skin, but has nothing of its tint; cream cloth
    has its yellow and little of its red."""
    c, tint = np.asarray(c, float), np.median(feature(shades)[:, :2], 0)
    share = feature(c)[..., :2] @ tint / max(tint @ tint, 1e-6)
    light = c.sum(-1) > WHITE[2] * np.median(np.asarray(shades).sum(-1))
    red = lambda c: (c[..., 0] - c[..., 1]) / np.maximum(c.sum(-1), 1e-6)
    yellow = lambda c: (c[..., 1] - c[..., 2]) / np.maximum(c[..., 0] - c[..., 2], 8)
    own, hue = (np.median(f(np.asarray(shades, float))) for f in (red, yellow))
    cream = np.clip((CREAM[0] - red(c) / max(own, 1e-6)) / .15, 0, 1) * np.clip((yellow(c) - max(CREAM[1], hue + .1)) / .05, 0, 1)
    return unlike(c, shades) + WHITE[1] * light * np.maximum(np.clip((WHITE[0] - share) / .15, 0, 1), cream)


class Eyes:
    """The pictures as hair_mask.py knows them: every view with the hair taken out of it. Places are in pixels
    of the front view: x from the middle, y downwards, z ahead."""
    def __init__(self, known, shows):
        """shows: the side of the body, -1 or 1, that the side view is taken from."""
        self.shows, self.views, self.human = shows, {}, known.get("human", False)
        self.behind = known.get("behind", False) and not self.human         # long hair is seen behind the body
        for v in known["views"]:
            hair = v["mask"] | v["line"]
            if len(known["hair"]) and hair.any() and not known.get("hat"):           # ends of its locks that lie on the shoulders
                rows = (np.arange(len(hair)) + .5) * v["k"] < known["chin"] + 1.3 * known["u"]
                like = v["on"] & rows[:, None] & ~hair
                like[like] = near(feature(v["a"][like]), known["hair"]) < LOCK
                hair |= joined(like | hair, hair) & (away(~hair, .4 * known["u"] / v["k"]) < .35 * known["u"] / v["k"])
                hair = grown(hair, max(1, .02 * known["u"] / v["k"]))
            clear = v["on"] & ~hair
            if not self.human and (~v["on"]).any():         # a studio's green between the strands, in their shade
                g = np.median(v["a"][~v["on"]].astype(float), 0)
                over = lambda c: c[..., int(g.argmax())] - np.delete(c, int(g.argmax()), -1).max(-1)
                if over(g) > 90:
                    clear &= over(v["a"].astype(float)) < .2 * over(g)
            a, inner = cleaned(unspilled(v["a"], v["on"]), clear, max(3, EDGE * len(clear)))
            self.views[v["name"]] = {**v, "raw": v["a"], "off": away(~v["on"], 20) * v["k"], "a": a, "plain": without_lines(a, clear, max(2, int(EDGE * len(clear)))), "hair": hair, "clear": clear, "inner": inner, "light": linear(a)}

    def spot(self, name, p):
        """Row and column of places in a view."""
        v = self.views[name]
        return p[..., 1] / v["k"] - .5, (p[..., 2 if name == "side" else 0] * v["sign"] + v["zero"]) / v["k"] - .5

    def read(self, name, what, p):
        r, c = self.spot(name, p)
        a = self.views[name][what]
        r, c = np.round(r).astype(int), np.round(c).astype(int)
        inside = (r >= 0) & (c >= 0) & (r < a.shape[0]) & (c < a.shape[1])
        return a[np.clip(r, 0, a.shape[0] - 1), np.clip(c, 0, a.shape[1] - 1)], inside

    def towards(self, name):
        """The way from the figure to the eye."""
        return {"front": np.array([0., 0, 1]), "back": np.array([0., 0, -1]), "side": np.array([float(self.shows), 0, 0])}[name]


class Body:
    """The bare body as its pictures show it: the arms hang. `level` is as it was built."""
    def __init__(self, project, marks, height, sole):
        own = project["objects"][0]
        k = height / (marks.row("sole") - marks.crown)
        self.k, self.sole = k, sole
        self.up = np.array(own["mesh"]["positions"]).reshape(-1, 3) / k
        self.tris = triangles_of(own["mesh"]["faces"])
        self.joint = shoulder(own, 1 / k)
        self.marks = [marks.at(n) for n in ("shoulder", "elbow", "wrist", "fingertip")]
        self.share = arm_share(self.up, self.joint)
        self.foot = marks.row("sole")
        self.p = self.pose(self.up, self.share)

    def pose(self, up, share):
        q = hang(up, share, self.joint, self.marks[:3], self.foot)
        return np.stack([q[:, 0], self.sole - q[:, 1], q[:, 2]], 1)


def normals(p, tris):
    """Of the corners, each facet counting by its area. (Rows go down: the turn of the corners is the other way round.)"""
    n = -np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    out = np.zeros_like(p)
    for i in range(3):
        np.add.at(out, tris[:, i], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def edges_of(tris):
    return np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1), axis=0)


class Reach:
    """How far the figure of the pictures stands out from a body, or stays behind it: measured where the body's
    own outline is, by a ray to the edge of the figure, and evened out over the skin between."""
    def __init__(self, eyes, body, limbs, far):
        """limbs: a number for every corner of the body: one for each arm, each leg and the trunk."""
        self.eyes, self.far, self.own = eyes, far, {}
        part = limbs[body.tris].max(1)
        for name, v in eyes.views.items():
            r, c = eyes.spot(name, body.p)
            depth = body.p @ eyes.towards(name)
            _, tri = nearest_surface(c + .5, r + .5, depth, body.tris, v["on"].shape, True)
            self.own[name] = v["own"] = np.where(tri >= 0, part[tri], -1)

    def sleeves(self, body, limbs, parts=24):
        """Where the arms are in the side view, as thick as the sleeves on them. Arms held out sideways point at the
        eye there and their sleeves hide the shoulders: the edge of a sleeve is not that of the trunk, nor are its
        colours. How thick a sleeve is, the front view tells all along the arm: as far as the figure goes on both sides of it."""
        front, side = self.eyes.views["front"], self.eyes.views["side"]
        out, long = self.own["side"] >= 10, np.abs(body.up[:, 0])
        steps = np.arange(0, self.far, .5)
        rows, columns = np.indices(out.shape)
        for arm in (10, 11):
            mine = limbs == arm
            at = np.linspace(long[mine].min(), long[mine].max(), parts + 1)
            middle = np.array([(body.p[q].min(0) + body.p[q].max(0)) / 2 for a, b in zip(at, at[1:])
                               if (q := mine & (long >= a - 1) & (long <= b + 1)).sum() > 2])
            way = np.gradient(middle, axis=0)[:, :2]
            way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
            across = np.stack([-way[:, 1], way[:, 0], 0 * way[:, 0]], 1)
            for m, d in zip(middle, across):
                thick = []
                for turn in (-1, 1):
                    on, there = self.eyes.read("front", "on", m + turn * d * steps[:, None])
                    thick.append(steps[np.argmin(on & there)] if not (on & there).all() else self.far)
                r, c = self.eyes.spot("side", m)
                out |= np.hypot(rows - r, columns - c) * side["k"] < min(thick)
        side["sleeve"] = grown(out, max(2, (2 if self.eyes.human else 1) * ROUND * len(out)))
        self.own["side"] = side["own"] = np.where(side["sleeve"], 10, self.own["side"])

    def measured(self, p, n, limb):
        """[(which corner, how far, how surely)]. Where the edge is that of the hair or of another limb, it is kept in
        `most`: the body does not go further than that."""
        out, self.most = [], np.full(len(p), np.inf)
        steps = np.arange(-.35 * self.far, self.far, .5)
        for name, v in self.eyes.views.items():
            flat = n * (1, 1, 0) if name != "side" else n * (0, 1, 1)
            size = np.linalg.norm(flat, axis=1)
            sure = np.clip((size - .8) / .15, 0, 1)
            pick = np.nonzero(sure > 0)[0]
            if name == "side":
                pick = pick[limb[pick] < 10]            # the arms lie before the trunk there
            way = flat[pick] / size[pick, None]
            q = p[pick, None] + way[:, None] * steps[None, :, None]
            on, there = self.eyes.read(name, "on", q)
            hair, _ = self.eyes.read(name, "hair", q)
            own, _ = self.eyes.read(name, "own", q) if "own" in v else (None, None)
            on &= there
            zero = int(np.argmin(np.abs(steps)))
            for i, a in enumerate(pick):
                line = on[i]
                if line[zero]:
                    ends = np.nonzero(~line[zero:])[0]
                    if not len(ends):
                        continue
                    j = zero + ends[0]
                else:
                    inner = np.nonzero(line[:zero])[0]
                    if not len(inner):
                        continue
                    j = inner[-1] + 1
                run, over = own[i, zero:j], np.nonzero(hair[i, zero:j + 1])[0]
                if self.eyes.behind and len(over) and steps[j] - steps[zero + over[-1]] < STRAND * self.far:
                    # Hair goes on behind it up to the edge, or a strand of it that the mask does not have
                    self.most[a] = min(self.most[a], steps[j] if hair[i, zero] else steps[zero + over[0]])
                    continue
                if hair[i, max(j - 6, 0):j + 1].any() or ((run >= 0) & (run != limb[a]) & (run != 0)).any() and limb[a] != 0 \
                        or limb[a] == 0 and (run >= 10).any():
                    self.most[a] = min(self.most[a], max(steps[j], 0))
                    continue
                out.append((a, steps[j], sure[a]))
        return out

    def spread(self, p, tris, found, rest=0.):
        """The measures (the last that were taken) carried over the whole surface."""
        e = edges_of(tris)
        w = 1 / np.maximum(np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1), .5)
        n = len(p)
        a, b = np.zeros((n, n)), np.zeros(n)
        np.add.at(a, (e[:, 0], e[:, 1]), -w)
        np.add.at(a, (e[:, 1], e[:, 0]), -w)
        np.add.at(a, (e[:, 0], e[:, 0]), w)
        np.add.at(a, (e[:, 1], e[:, 1]), w)
        a[np.arange(n), np.arange(n)] += 1e-4
        b += 1e-4 * rest
        for i, d, sure in found:
            a[i, i] += sure
            b[i] += sure * d
        out, held = np.linalg.solve(a, b), np.zeros(n, bool)
        for _ in range(4):
            over = ~held & (out > self.most + 1)
            if not over.any():
                break
            held |= over
            a[over, over] += 1
            b[over] += self.most[over]
            out = np.linalg.solve(a, b)
        return out


class Seen:
    """What the pictures show at places of a surface."""
    def __init__(self, eyes, p, tris, legs, arms, slack=3.):
        """legs: which triangles are of a leg; arms: (corners, triangles) of the arms, which hide the trunk from the side."""
        self.eyes, self.slack, self.deep, self.leg = eyes, slack, {}, {}
        for name, v in eyes.views.items():
            r, c = eyes.spot(name, p)
            self.deep[name], tri = nearest_surface(c + .5, r + .5, p @ eyes.towards(name), tris, v["on"].shape, True)
            self.leg[name] = (tri >= 0) & np.asarray(legs)[tri]
        r, c = eyes.spot("side", arms[0])
        hidden = np.isfinite(nearest_surface(c + .5, r + .5, arms[0][:, 0], arms[1], eyes.views["side"]["on"].shape))
        self.arm = grown(hidden, max(2, ROUND * len(hidden))) | eyes.views["side"].get("sleeve", False)

    def at(self, q, n, leg, arm):
        """[(view, how squarely it looks there, whether it sees the place and no hair before it, its row and column)].
        leg: whether the places are on a leg. One leg hides the other from the side: its inner side is taken to look
        like the outer one, and the far one like the near one. Arms and legs that no picture shows from behind look
        there as they do in front."""
        out = []
        for name, v in self.eyes.views.items():
            r, c = self.eyes.spot(name, q)
            r, c = np.round(r).astype(int), np.round(c).astype(int)
            ok = (r >= 0) & (c >= 0) & (r < v["on"].shape[0]) & (c < v["on"].shape[1])
            r, c = np.clip(r, 0, v["on"].shape[0] - 1), np.clip(c, 0, v["on"].shape[1] - 1)
            way = self.eyes.towards(name)
            face = n @ way
            open_ = (face > .05) & (q @ way > self.deep[name][r, c] - self.slack)
            if name == "front" and "back" not in self.eyes.views:
                like = (leg | arm) & (face < 0) & (q[:, 2] < self.deep[name][r, c] + self.slack)
                face, open_ = np.where(like, .7 * np.abs(face), face), open_ | like
            if name == "side":
                open_ &= ~self.arm[r, c]
                like = leg & self.leg[name][r, c] & ~open_
                face, open_ = np.where(like, .7 * np.abs(face), face), open_ | like
            out.append((name, face, ok & open_ & v["inner"][r, c], r, c))
        return out


class Net:
    """The surface of the body under a fine net of places, `n` to an edge: what the pictures show is kept there."""
    def __init__(self, tris, n):
        """tris: of the body, those that clothes can lie on."""
        self.tris, self.n = tris, n
        i, j = np.mgrid[0:n + 1, 0:n + 1]
        ok = i + j <= n
        w = np.stack([n - i[ok] - j[ok], i[ok], j[ok]], 1)
        self.row = np.full((n + 1, n + 1), -1)
        self.row[i[ok], j[ok]] = np.arange(len(w))
        code = tris[:, None] * (n + 1) + w[None]
        code = np.sort(np.where(w[None] > 0, code, -1), -1).reshape(-1, 3)
        key = (code[:, 0] + 1) * 1000003 + code[:, 1] + 1
        key = key * 1000003 + code[:, 2] + 1
        _, first, at = np.unique(key, return_index=True, return_inverse=True)
        self.at = at.reshape(len(tris), -1)                     # the number of every place of a triangle
        self.tri, self.w = first // len(w), w[first % len(w)] / n
        a = self.row[i[ok & (i + j < n)], j[ok & (i + j < n)]]
        b, c = (self.row[i[ok & (i + j < n)] + d, j[ok & (i + j < n)] + 1 - d] for d in (1, 0))
        low = ok & (i + j < n - 1)
        d = self.row[i[low] + 1, j[low] + 1]
        e, f = self.row[i[low] + 1, j[low]], self.row[i[low], j[low] + 1]
        small = np.concatenate([np.stack([a, b, c], 1), np.stack([e, d, f], 1)])
        self.small = self.at[:, small].reshape(-1, 3)
        self.edges = edges_of(self.small)

    def of(self, v):
        """Something known at the body's corners, at the places of the net."""
        return (v[self.tris[self.tri]] * (self.w if v.ndim == 1 else self.w[..., None])).sum(1)

    def nearest(self, tri, w):
        """The places nearest to points given by their triangle and the shares of its corners."""
        i, j = np.round(w[..., 1] * self.n).astype(int), np.round(w[..., 2] * self.n).astype(int)
        i = np.clip(i, 0, self.n)
        return self.at[tri, self.row[i, np.clip(j, 0, self.n - i)]]

    def evened(self, cost, weight, turns=250, start=None):
        """The share, 0 to 1, of every place in the set with the least sum of costs inside it and of the weights of
        the edges round it."""
        a, b = self.edges.T
        n = len(cost)
        d = np.maximum(np.bincount(a, weight, n) + np.bincount(b, weight, n), 1e-3)
        x, y = start or ((cost < 0).astype(float), np.zeros(len(a)))
        e = x.copy()
        for _ in range(turns):
            y = np.clip(y + .5 * (e[b] - e[a]), -1, 1)
            f = y * weight
            new = np.clip(x - (cost + np.bincount(b, f, n) - np.bincount(a, f, n)) / d, 0, 1)
            e, x = 2 * new - x, new
        return x, y


def dimmed(c, shades):
    """As unlike(), but darker than the skin counts less than of another hue."""
    f, out = feature(c), np.inf
    for q in feature(shades):
        d = f - q
        out = np.minimum(out, d[..., 0] ** 2 + d[..., 1] ** 2 + (d[..., 2] * np.where(d[..., 2] < 0, DEEP, 1)) ** 2)
    return np.sqrt(out)


class Skin:
    """Where the body is bare in the pictures, on a net over it. `P`: the body grown to the outline of the pictures."""
    def __init__(self, eyes, body, P, grown_by, shades, keep, tall, ends, limbs, arms, loose=False):
        self.eyes, self.body, self.tall, self.loose, self.skins = eyes, body, tall, loose, {}
        self.low = body.sole - .3 * tall
        tris = body.tris[keep]
        long = np.percentile(np.linalg.norm(P[tris[:, 1]] - P[tris[:, 0]], axis=1), 90)
        self.net = net = Net(tris, int(np.clip(np.ceil(long / (.008 * tall)), 4, 14)))
        self.keep = np.nonzero(keep)[0]
        n = normals(P, body.tris)
        self.p, m = net.of(P), net.of(n)
        legs = (limbs == 1) | (limbs == 2)
        self.leg, self.arm = net.of(legs.astype(float)) > .5, net.of((limbs >= 10).astype(float)) > .5
        self.n = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        self.colour, self.squarely, self.plain = self.look(Seen(eyes, P, body.tris, legs[body.tris].all(1), arms, .005 * tall))
        self.seen = self.squarely > 0
        self.out = net.of(grown_by)
        self.mirror = self.twins()
        light = np.median(np.asarray(shades)[:-4].sum(1)) if len(shades) > 8 else np.median(np.asarray(shades).sum(1))
        self.ground = np.zeros(len(self.p))      # where a surface of its own cannot be: a picture shows the ground there
        if loose:
            for name in eyes.views:
                off, inside = eyes.read(name, "off", self.p)
                self.ground = np.maximum(self.ground, inside & (off > np.where(self.n @ eyes.towards(name) > .5, BESIDE, 2.5 * BESIDE) * tall))
        self.shades = shades = self.shaded(np.asarray(shades, float), net.of(ends), light)
        self.far, self.plainly = np.full(len(self.p), BARE[0]), np.full(len(self.p), SURE)
        self.far[self.seen] = (unlike if eyes.human else unlike_skin)(self.colour[self.seen], shades) + DIM[1] * np.clip(DIM[0] - self.colour[self.seen].sum(1) / light, 0, 1)
        if eyes.human:          # skin in deep shade keeps its hue. (On the chest it may stay a layer: tattoos are painted on that)
            top, low = getattr(body, "pit", (9e9, 9e9))         # and so may the trunk under the arm, down to where an armhole ends
            pit = (np.abs(self.n[:, 0]) > .5) & (self.p[:, 1] > top) & (self.p[:, 1] < low)
            limb = self.limb = self.leg | self.arm | loose | (self.p[:, 1] < getattr(body, "nape", -9e9)) | pit
            q, self.plainly = self.seen & limb, np.where(limb, LIMB, SURE)
            self.far[q] = dimmed(self.colour[q], shades)
            self.pit = pit
            self.far[self.under_hair(light)] = 0
        a, b, c = (self.p[net.small[:, i]] for i in range(3))
        self.area = np.bincount(net.small.ravel(), np.repeat(np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6, 3), len(self.p))
        e = net.edges
        step = np.linalg.norm(self.colour[e[:, 0]] - self.colour[e[:, 1]], axis=1) * (self.seen[e].all(1))
        self.weight = 1.2 * (np.exp(-(step / 40) ** 2) + .15)
        state = net.evened(self.cost(), self.weight)
        self.bare = state[0]
        for _ in range(2):                      # leather may look like skin in the shade: then it looks more like other leather
            sure = self.seen & (self.bare < .5) & (self.far > BARE[0] + BARE[1])
            if sure.sum() < 50:
                break
            state = net.evened(self.cost(feature(self.colour[sure])), self.weight, 90, state)
            self.bare = state[0]
        self.cloth = self.whole_ends(self.without_isles(self.bare < .5), ends)
        if eyes.human:
            self.cloth = self.without_isles(self.smooth(self.cloth, HEM * tall))
        self.fill()

    def under_hair(self, light):
        """Which places of the neck are in the shadow of the hair right above them."""
        out = np.zeros(len(self.p), bool)
        near_ = self.p[:, 1] < getattr(self.body, "nape", -9e9)
        c = self.colour
        red = (c[:, 0] - c[:, 2] > .06 * c.sum(1)) & (c.sum(1) < SHADOW[1] * light)
        for name in self.eyes.views:
            for t in np.linspace(0, 1, 6):
                hair, there = self.eyes.read(name, "hair", self.p - (0, t * SHADOW[0] * self.tall, 0))
                out |= hair & there & (self.n @ self.eyes.towards(name) > PLAINLY)
        return out & near_ & red & self.seen

    def shaded(self, shades, ends, light):
        """The skin's colours with those that it has in the shade, if a hand shows them."""
        q = (ends > 1.5) & (self.squarely > PLAINLY)
        if q.sum() < 20:
            return shades
        c = self.plain[q]
        far = unlike(c, shades)
        red = (c[:, 1] - c[:, 2]) < .2 * (c[:, 0] - c[:, 2])        # the shade is red; leather and pale cloth are not
        more = red & (far > SURE) & (far < SHADE[1]) & (c.sum(1) > SHADE[0] * light) & (c.sum(1) < .97 * light)
        if (far <= SURE).mean() < .15 or ((far < .2) | more).mean() < .8 or more.sum() < 10:
            return shades
        return np.concatenate([shades, c[more][::max(1, more.sum() // 40)]])

    def without_isles(self, on):
        """The set without spots too small to be anything, and without small holes."""
        for side in (True, False):
            m = on == side
            root = np.where(m, np.arange(len(m)), -1)
            a, b = self.net.edges[m[self.net.edges].all(1)].T
            while True:
                low, new = np.minimum(root[a], root[b]), root.copy()
                np.minimum.at(new, a, low)
                np.minimum.at(new, b, low)
                new = np.where(m, new[new], -1)
                if (new == root).all():
                    break
                root = new
            size = np.bincount(root[m], self.area[m], len(m))
            gone = size < (ISLE * self.tall) ** 2
            if side and self.eyes.human:            # a fold, a muscle or a shade drawn on a bare limb is no cloth
                known = m & (self.squarely > 0)
                n, turn = np.bincount(root[known], self.area[known], len(m)), np.stack([np.bincount(root[m], (self.n[:, i] * self.area)[m], len(m)) for i in range(3)], 1)
                gone |= ((np.linalg.norm(turn, axis=1) > .35 * size) & (size < (PATCH[0] * self.tall) ** 2)
                         & (np.bincount(root[known], (self.far * self.area)[known], len(m)) < PATCH[1] * n))
            if not side:            # a larger hole too, if what shows in it is not quite the skin's colour
                known = m & (self.squarely > 0)
                n = np.bincount(root[known], self.area[known], len(m))
                turn = np.stack([np.bincount(root[m], (self.n[:, i] * self.area)[m], len(m)) for i in range(3)], 1)
                round_ = np.linalg.norm(turn, axis=1) < .35 * size          # it goes all round a limb: bare between two bands
                gone |= ~round_ & (size < (HOLE * self.tall) ** 2) & (np.bincount(root[known], (self.far * self.area)[known], len(m)) > (SURE + .02) * np.maximum(n, 1e-9)) & (n > 0)
                if self.eyes.human:         # and one that no picture shows
                    shown = np.bincount(root[m], ((self.squarely > PLAINLY) * self.area)[m], len(m))
                    gone |= ~round_ & (size < (HOLE * self.tall) ** 2) & (shown < .3 * size)
                gone[root[m & (self.p[:, 1] < self.p[:, 1].min() + .02 * self.tall)]] = False         # the neck is no hole
            on = np.where(m & gone[root], not side, on)
        return on

    def smooth(self, on, wide):
        """The set with its borders evened out: small tongues and notches go, a band keeps its width, and what is too
        thin for this stays as it is."""
        out, reach = on.copy(), 2.5 * wide
        a, b = self.net.edges.T
        rim = np.zeros(len(on), bool)
        rim[self.net.edges[on[a] != on[b]].ravel()] = True
        if not rim.any():
            return on
        far = lambda q, p: np.maximum((q ** 2).sum(1)[:, None] + (p ** 2).sum(1) - 2 * q @ p.T, 0)
        line = self.p[rim]
        close = np.zeros(len(on), bool)
        for part in np.array_split(np.arange(len(on)), len(on) // 4000 + 1):
            close[part] = far(self.p[part], line).min(1) < reach ** 2
        for part in np.array_split(np.nonzero(close)[0], close.sum() // 1000 + 1):
            use = np.nonzero(((self.p > self.p[part].min(0) - reach) & (self.p < self.p[part].max(0) + reach)).all(1))[0]
            w = np.exp(-far(self.p[part], self.p[use]) / (2 * wide ** 2)) * self.area[use] * (self.n[part] @ self.n[use].T > .2)
            out[part] = w @ on[use] > .5 * w.sum(1)
        for side in (True, False):
            root = linked(self.net.small[(on[self.net.small] == side).all(1)], len(on))
            m = on == side
            gone = np.bincount(root[m], ((out != on) * self.area)[m], len(on)) > .35 * np.bincount(root[m], self.area[m], len(on))
            out[m & gone[root]] = side
        return out

    def without_threads(self, on, wide=2):
        """The set without parts that are only so many places wide on either side."""
        a, b = self.net.edges.T
        rest = on.copy()
        for grow in [False] * wide + [True] * (wide + 1):
            new = rest.copy()
            new[a[rest[b] == grow]] = grow
            new[b[rest[a] == grow]] = grow
            rest = new
        return rest & on

    def whole_ends(self, on, ends):
        """A hand is in a glove or it is not, a foot in a shoe. ends: for the body's corners, > 0 on hands and feet."""
        end = self.net.of(ends) > .5
        for side in (-1, 1):
            for low in (False, True):
                m = end & (self.p[:, 0] * side > 0) & ((self.p[:, 1] > self.low) == low)
                q = m & (self.squarely > PLAINLY)
                if q.any():
                    far = self.far[q] if low else (unlike if self.eyes.human else unlike_skin)(self.plain[q], self.shades)      # (the lines between the fingers are no glove)
                    worn = np.average(far > BARE[0] + BARE[1], weights=self.area[q]) > GLOVE
                    on = np.where(m, worn or not low and np.percentile(far, 25) > PALE, on)
        return on

    def fill(self):
        """A colour for places that no picture shows: that of the other side, else what is found round them."""
        c, known = linear(self.plain), (self.squarely > PLAINLY) & self.cloth        # what is drawn on a cloth is not repeated
        other = ~known & known[self.mirror] & self.cloth
        c[other], known = c[self.mirror][other], known | other
        self.whole = c
        self.tinged = self.widened(self.beside_skin(c, known), 1) & known
        known = known & ~self.tinged
        cloth = self.widened(self.cloth, 4)         # a border runs between the places: some of its colours are looked up beyond it
        hue = lambda c: c / np.maximum(c.sum(-1, keepdims=True), 1e-6)
        bare = np.linalg.norm(hue(linear(self.plain)) - np.median(hue(linear(self.shades)), 0), axis=1) < .1
        self.tinged |= ~self.cloth & (bare | (self.squarely <= PLAINLY))        # the end of a strap stays as it is
        want, have = np.nonzero(~known & cloth)[0], np.nonzero(known)[0]
        if not len(have) or not len(want):
            return
        some = lambda q: q[::max(1, len(q) // 4000)]
        body = self.p * (1, ALONG, 1)       # what goes round the body goes on round it
        limb = self.net.of(self.body.up) * (ALONG, 1, 1) + np.where(self.p[:, :1] > 0, 1, -1) * 1e4       # and round an arm, each only from itself
        self.repeated(c, want[~self.arm[want]], some(have), body)
        plain = have[self.arm[have] & (self.squarely[have] > FACING)]
        if len(plain):
            self.repeated(c, want[self.arm[want]], some(plain), limb)
        self.fingers(c)

    def repeated(self, c, want, have, far):
        """The places `want` take the colours of those of `have` that are nearest to them in `far`."""
        for part in np.array_split(want, len(want) // 1500 + 1) if len(want) else ():
            d = (far[part] ** 2).sum(1)[:, None] + (far[have] ** 2).sum(1) - 2 * far[part] @ far[have].T
            near_ = np.argpartition(d, min(6, len(have) - 1), 1)[:, :6]
            w = 1 / (np.take_along_axis(d, near_, 1).clip(0) + 1)
            self.whole[part] = (c[have[near_]] * w[..., None]).sum(1) / w.sum(1, keepdims=True)

    def fingers(self, c):
        """Fingers are too thin for what a picture shows on them: every length of them has one colour, the lines and
        the ground between them left out."""
        if not getattr(self.body, "along", None):
            return
        a, b = self.body.along
        up = self.net.of(self.body.up)
        t = (np.abs(up[:, 0]) - a) / (b - a)
        for side in (-1, 1):
            for lo, hi in ((.38, .68), (.68, 2)):
                q = self.arm & self.cloth & (up[:, 0] * side > 0) & (t > lo) & (t <= hi)
                known = q & (self.squarely > PLAINLY)
                if known.sum() > 5:
                    light = c[known].sum(1)
                    self.whole[q] = np.median(c[known][light >= np.median(light)], 0)
                    self.tinged |= q

    def skinlike(self, c):
        """Which colours are those of bare skin, in a drawing."""
        return unlike_skin(screen(c), self.shades) < BLOT[0]

    def flesh(self, name):
        """Where a view shows bare skin, with the line drawn round it: a patch of it, not a thin trim of such a colour."""
        if name not in self.skins:
            v = self.eyes.views[name]
            r = max(2, int(FLESH * self.tall / v["k"]))
            self.skins[name] = grown(opened(v["on"] & (unlike_skin(v["plain"], self.shades) < BLOT[0]), r), max(2, r // 2))
        return self.skins[name]

    def widened(self, on, wide):
        """The set with so many places round it."""
        a, b = self.net.edges.T
        for _ in range(wide):
            new = on.copy()
            new[a[on[b]]] = new[b[on[a]]] = True
            on = new
        return on

    def beside_skin(self, c, known, wide=4):
        """Which places at the border of a cloth have some of the skin's colour, or of its shade, in theirs."""
        rim = self.widened(~self.cloth, wide) & self.cloth & known
        inner = known & self.cloth & ~rim
        rim &= self.widened(inner, wide + 1)            # a strap is all border: its colour is its own
        if not rim.any() or not inner.any():
            return rim & False
        hue = lambda c: c / np.maximum(c.sum(-1, keepdims=True), 1e-6)         # a darker seam is of the cloth
        own, skin = hue(self.carried(c, inner, self.cloth)), np.median(hue(linear(self.shades)), 0)
        way, off = skin - own, hue(c) - own
        size = np.maximum(np.linalg.norm(way, axis=1), 1e-6)
        along = (way * off).sum(1) / size
        pale = self.carried(c.sum(1)[:, None], inner, self.cloth)[:, 0]
        out = rim & (size > .05) & (along > .2 * size) & (along > .7 * np.linalg.norm(off, axis=1)) & (along < 1.5 * size) & (pale > .15)
        # Cream beside blue looks like blue with skin in it: only where all of the cloth close by is of one colour
        centres, share, kind = kmeans(hue(c[inner]), 12)
        for k in np.nonzero(share > .003)[0]:
            of = np.zeros(len(c), bool)
            of[np.nonzero(inner)[0][kind == k]] = True
            out &= ~(self.widened(of, 2 * wide) & (np.linalg.norm(own - centres[k], axis=1) > .08))
        return out

    def carried(self, v, known, within=None):
        """Values known at some places, carried on over the others from neighbour to neighbour."""
        e = self.net.edges if within is None else self.net.edges[within[self.net.edges].all(1)]
        (a, b), v, known, n = e.T, v.copy(), known.copy(), len(v)
        while True:
            many = np.bincount(a, known[b], n) + np.bincount(b, known[a], n)
            new = ~known & (many > 0)
            if not new.any():
                return v
            total = np.stack([np.bincount(a, known[b] * q[b], n) + np.bincount(b, known[a] * q[a], n) for q in v.T], 1)
            v[new], known = total[new] / many[new][:, None], known | new

    def cost(self, cloth=None):
        """What speaks against bare skin at every place. cloth: colours that are surely not skin."""
        cost = np.clip((self.far - BARE[0]) / BARE[1], -1, 1)
        if cloth is not None:
            c, share, _ = kmeans(cloth, 24)
            near_cloth = near(feature(self.colour), c[share > .003])
            cost = np.where(self.far > self.plainly, np.maximum(cost, np.clip((self.far - near_cloth - .02) / .06, -1, 1)), cost)
        cost = np.where(self.ground > 0, -1, cost * self.seen)
        cost = cost + .35 * cost[self.mirror] * np.where(self.seen, 1, 2)
        cost = np.where(self.seen | self.seen[self.mirror], cost, .4 * self.carried(cost[:, None], self.seen | self.seen[self.mirror])[:, 0])
        # Skin does not stand out from the body: what does is a cloth that looks like it. But the edge of the figure is
        # that of whatever stands out furthest there, so it does not speak against what plainly is skin
        doubt = np.clip((self.far - self.plainly) / (BARE[0] - self.plainly), 0, 1)
        return cost + self.seen * doubt * np.clip((self.out / self.tall - .016) / .012, 0, 1.2)

    def look(self, S):
        colour, best, plain = np.zeros((len(self.p), 3)), np.zeros(len(self.p)), np.zeros((len(self.p), 3))
        for name, face, ok, r, c in S.at(self.p, self.n, self.leg, self.arm):
            better = ok & (face > np.maximum(best, .2))
            best[better], colour[better] = face[better], self.eyes.views[name]["a"][r[better], c[better]]
            plain[better] = self.eyes.views[name]["plain"][r[better], c[better]]
        return colour, best, plain

    def twins(self, wide=3.):
        """For every place one close to where it would be on the other side of the body."""
        up = self.net.of(self.body.up)
        code = lambda q: ((q[:, 0] + 9000) * 20011 + q[:, 1]) * 20011 + q[:, 2]
        cell, want = np.floor(up / wide).astype(np.int64), up * (-1, 1, 1)
        codes, first = np.unique(code(cell), return_index=True)
        best, out = np.full(len(up), 2 * wide), np.arange(len(up))
        for i in range(8):
            c = code(np.floor(want / wide - .5).astype(np.int64) + (i >> 2, i >> 1 & 1, i & 1))
            at = np.clip(np.searchsorted(codes, c), 0, len(codes) - 1)
            far = np.where(codes[at] == c, np.linalg.norm(up[first[at]] - want, axis=1), 9e9)
            out, best = np.where(far < best, first[at], out), np.minimum(far, best)
        return out


class Cut:
    """The body cut along the borders of what lies on it. Every corner of a triangle knows where in the body's own
    triangle it lies (`home`, `w`), so that anything known of the body, or of the net over it, is known here."""
    def __init__(self, net, labels, p, least, rings=(), up=None):
        """labels: of the places of the net; p: the body's corners; least: an edge shorter than this is not divided;
        rings: [(side, from, to, label)] of the bands round the level arms of the body `up`."""
        self.net, self.labels, self.p, self.least, self.rings, self.up = net, labels, p, least, rings, up
        self.home = np.arange(len(net.tris))
        self.w = np.tile(np.eye(3), (len(net.tris), 1, 1))
        names = {}
        self.t = np.array([[names.setdefault(int(v), len(names)) for v in f] for f in net.tris])
        self.count = len(names)
        for _ in range(8):
            if not self.divided():
                break
        self.pieces()

    def place(self, home, w):
        return (self.p[self.net.tris[home]] * w[..., None]).sum(-2)

    def seen(self, home, w):
        out = self.labels[self.net.nearest(home, w)]
        if self.rings:
            x = (self.up[self.net.tris[home], 0] * w).sum(-1)
            for side, a, b, label in self.rings:
                out = np.where((x * side > a) & (x * side < b), label, out)
        return out

    def mended(self, least):
        """Fills holes in the cloth that are smaller than this."""
        x = self.place(self.home[:, None], self.w)
        size = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) / 2
        bare = self.label == 0
        root = linked(self.t[bare], self.t.max() + 1)[self.t[:, 0]]
        small = bare & (np.bincount(root[bare], size[bare], self.t.max() + 1)[root] < least)
        beside = {tuple(sorted((int(f[i]), int(f[i - 1])))): int(k) for f, k in zip(self.t[~bare], self.label[~bare]) for i in range(3)}
        for r in np.unique(root[small]):
            m = small & (root == r)
            near_ = [beside[e] for f in self.t[m] for i in range(3) if (e := tuple(sorted((int(f[i]), int(f[i - 1]))))) in beside]
            if near_:
                self.label[m] = max(set(near_), key=near_.count)

    def corners(self):
        """The label of every corner: the most common one round it."""
        kinds = self.labels.max() + 1
        votes = np.zeros((self.count, kinds))
        for i in range(3):
            for t in (.12, .3):
                w = (1 - t) * self.w[:, i] + t * self.w.mean(1)
                np.add.at(votes, (self.t[:, i], self.seen(self.home, w)), 1)
        return votes.argmax(1)

    def crossings(self, a, b, la, lb, steps=17):
        """Where on the edges between the places a and b, (home, w) each, one label takes over from the other: 0 to 1."""
        t = np.linspace(0, 1, steps)
        w = a[1][:, None] * (1 - t[None, :, None]) + b[1][:, None] * t[None, :, None]
        seen = self.seen(a[0][:, None], w)
        first, last = np.cumsum(seen != la[:, None], 1), np.cumsum((seen != lb[:, None])[:, ::-1], 1)[:, ::-1]
        miss = np.concatenate([last[:, :1], first[:, :-1] + last[:, 1:], first[:, -1:]], 1)      # before which place it changes
        best = np.abs(np.where(miss == miss.min(1, keepdims=True), np.arange(steps + 1), np.nan) - 0)
        return np.clip((np.nanmean(best, 1) - .5) / (steps - 1), 0, 1)

    def misfit(self):
        """For every triangle the share of it that is not what its corners make of it."""
        n = 8
        i, j = np.mgrid[0:n, 0:n]
        ok = i + j < n
        q = np.stack([(i[ok] + 1 / 3) / n, (j[ok] + 1 / 3) / n], 1)
        q = np.concatenate([1 - q.sum(1, keepdims=True), q], 1)
        seen = self.seen(self.home[:, None], (self.w[:, None] * q[None, :, :, None]).sum(2))
        l = self.corners()[self.t]
        guess = np.repeat(l[:, :1], len(q), 1)
        for o in range(3):
            a, b = (o + 1) % 3, (o + 2) % 3
            odd = np.nonzero((l[:, a] == l[:, b]) & (l[:, o] != l[:, a]))[0]
            if not len(odd):
                continue
            f, g = (np.maximum(self.crossings((self.home[odd], self.w[odd, o]), (self.home[odd], self.w[odd, k]), l[odd, o], l[odd, k]), .02) for k in (a, b))
            near_corner = q[None, :, a] / f[:, None] + q[None, :, b] / g[:, None] < 1
            guess[odd] = np.where(near_corner, l[odd, o][:, None], l[odd, a][:, None])
        three = (l[:, 0] != l[:, 1]) & (l[:, 1] != l[:, 2]) & (l[:, 0] != l[:, 2])
        return np.where(three, .5, (seen != guess).mean(1))

    def divided(self, bad=.1):
        """Halves the longest edges of triangles that do not follow the borders. False: there are none left."""
        x = self.place(self.home[:, None], self.w)
        long = np.stack([np.linalg.norm(x[:, (i + 1) % 3] - x[:, i], axis=1) for i in range(3)], 1)
        worst = np.nonzero((self.misfit() > bad) & (long.max(1) > self.least))[0]
        halved = {}
        for k in worst:
            i = int(long[k].argmax())
            halved.setdefault(tuple(sorted((int(self.t[k, i]), int(self.t[k, (i + 1) % 3])))), None)
        if not halved:
            return False
        for e in halved:
            halved[e] = self.count
            self.count += 1
        t, home, w = [], [], []
        for f, h, c in zip(self.t.tolist(), self.home.tolist(), self.w):
            mids = [halved.get(tuple(sorted((f[i], f[(i + 1) % 3])))) for i in range(3)]
            ring, at = [], []
            for i in range(3):
                ring.append(f[i])
                at.append(c[i])
                if mids[i] is not None:
                    ring.append(mids[i])
                    at.append((c[i] + c[(i + 1) % 3]) / 2)
            for a, b, d in fan(ring, [m is not None for m in mids]):
                t.append([ring[a], ring[b], ring[d]])
                home.append(h)
                w.append([at[a], at[b], at[d]])
        self.t, self.home, self.w = np.array(t), np.array(home), np.array(w)
        return True

    def pieces(self):
        """Cuts the triangles along the borders: `label` is of the triangles then."""
        l = self.corners()
        for _ in range(3):          # a border that passes close by a corner goes through it
            e = np.concatenate([self.t[:, [i, (i + 1) % 3]] for i in range(3)])
            f = np.concatenate([self.crossings((self.home, self.w[:, i]), (self.home, self.w[:, (i + 1) % 3]), l[self.t[:, i]], l[self.t[:, (i + 1) % 3]]) for i in range(3)])
            differ = l[e[:, 0]] != l[e[:, 1]]
            close = np.full(self.count, 1.)
            np.minimum.at(close, e[differ, 0], f[differ])
            np.minimum.at(close, e[differ, 1], 1 - f[differ])
            move = close < .1
            if not move.any():
                break
            new = l.copy()
            for (a, b) in e[differ]:
                if move[a] and close[a] <= close[b]:
                    new[a] = l[b]
                elif move[b]:
                    new[b] = l[a]
            l = new
        cut, t, home, w, label = {}, [], [], [], []

        def add(ring, at, h, k):
            for i in range(1, len(ring) - 1):
                t.append([ring[0], ring[i], ring[i + 1]])
                home.append(h)
                w.append([at[0], at[i], at[i + 1]])
                label.append(k)
        for f, h, c in zip(self.t.tolist(), self.home.tolist(), self.w):
            k = [int(l[v]) for v in f]
            if len(set(k)) == 1:
                add(f, c, h, k[0])
                continue
            mid, share = [None] * 3, [0] * 3
            for i in range(3):
                j = (i + 1) % 3
                if k[i] == k[j]:
                    continue
                e = tuple(sorted((f[i], f[j])))
                if e not in cut:
                    a, b = (i, j) if f[i] == e[0] else (j, i)
                    x = self.crossings((np.array([h]), c[a][None]), (np.array([h]), c[b][None]), np.array([k[a]]), np.array([k[b]]))[0]
                    cut[e] = self.count, float(np.clip(x, .1, .9))
                    self.count += 1
                mid[i] = cut[e][0]
                x = cut[e][1] if f[i] == e[0] else 1 - cut[e][1]
                share[i] = c[i] * (1 - x) + c[j] * x
            if len(set(k)) == 2:
                o = next(i for i in range(3) if k[i] != k[(i + 1) % 3] and k[i] != k[(i + 2) % 3])
                a, b = (o + 1) % 3, (o + 2) % 3
                add([f[o], mid[o], mid[b]], [c[o], share[o], share[b]], h, k[o])
                add([mid[o], f[a], f[b], mid[b]], [share[o], c[a], c[b], share[b]], h, k[a])
            else:
                for i in range(3):
                    j = (i + 2) % 3
                    add([f[i], mid[i], self.count, mid[j]], [c[i], share[i], c.mean(0), share[j]], h, k[i])
                self.count += 1
        self.t, self.home, self.w, self.label = np.array(t), np.array(home), np.array(w), np.array(label)


def fan(ring, split):
    """The triangles of a triangle with points on some of its edges."""
    n = sum(split)
    if n == 0:
        return [(0, 1, 2)]
    if n == 3:
        return [(0, 1, 5), (1, 2, 3), (3, 4, 5), (1, 3, 5)]
    if n == 1:
        i = split.index(True) + 1
        return [(i, (i + 1) % 4, (i + 2) % 4), (i, (i + 2) % 4, (i + 3) % 4)]
    free = split.index(False)           # the edge without a point: from corner `free` to the next
    at = [0, 0, 0]
    k = 0
    for i in range(3):
        at[i] = k
        k += 2 if split[i] else 1
    a, b = at[free], at[(free + 1) % 3]
    m, c, q = (b + 1) % 5, (b + 2) % 5, (b + 3) % 5
    return [(m, c, q), (a, b, m), (a, m, q)]


class Skirt:
    """Cloth that hangs over both legs: a tube round them, as wide as the figure in every row. It stands in for the
    body where Net, Skin and Garment ask for one."""
    SIDES = 20

    def __init__(self, eyes, body, top, low, tall):
        """top, low: the rows between which it is looked for."""
        views, rows = eyes.views, np.linspace(top, low, max(3, int(np.ceil((low - top) / (.022 * tall))) + 1))
        near_ = body.p[(body.p[:, 1] > top - .03 * tall) & (body.p[:, 1] < top + .03 * tall) & (body.share < .5)]
        middle = (near_[:, 2].min() + near_[:, 2].max()) / 2

        def reach(name, y, limit):
            """The figure round the middle in a row of a view: gaps between the legs do not end it."""
            v = views[name]
            r = int(np.clip(round(y / v["k"] - .5), 0, len(v["on"]) - 1))
            x = np.sort(((np.nonzero(v["clear"][r])[0] + .5) * v["k"] - v["zero"]) * v["sign"])
            if not len(x):
                return None
            at = middle if name == "side" else 0
            groups = np.split(x, np.nonzero(np.diff(x) > .035 * tall)[0] + 1)
            g = [q for q in groups if q[0] < at + limit and q[-1] > at - limit]
            return (min(q[0] for q in g), max(q[-1] for q in g)) if g else None
        size = []
        for y in rows:
            a = [q for n in ("front", "back") if n in views and (q := reach(n, y, .09 * tall))]
            b = reach("side", y, .06 * tall)
            size.append([min(q[0] for q in a), max(q[1] for q in a), *b] if a and b else [np.nan] * 4)
        size = np.array(size)
        for k in range(4):
            ok = np.isfinite(size[:, k])
            size[:, k] = np.interp(rows, rows[ok], size[ok, k])
            grow = np.maximum.accumulate if k % 2 else np.minimum.accumulate       # it hangs: it does not get narrower downwards
            size[:, k] = grow(size[:, k])
        hips = np.array([near_[:, 0].min(), near_[:, 0].max(), near_[:, 2].min(), near_[:, 2].max()]) + np.array([-1, 1, -1, 1]) * .012 * tall
        slope = (rows - rows[0])[:, None] * FLARE
        size[:, ::2] = np.maximum(size[:, ::2], hips[::2] - slope)
        size[:, 1::2] = np.minimum(size[:, 1::2], hips[1::2] + slope)
        a = np.arange(self.SIDES) * 2 * np.pi / self.SIDES + np.pi / self.SIDES
        c, d = np.sin(a), np.cos(a)
        c, d = np.sign(c) * np.abs(c) ** .8, np.sign(d) * np.abs(d) ** .8        # rounder than a box, fuller than an ellipse
        p = []
        for y, (x0, x1, z0, z1) in zip(rows, size):
            p.append(np.stack([(x0 + x1) / 2 + c * (x1 - x0) / 2, np.full(self.SIDES, y), (z0 + z1) / 2 + d * (z1 - z0) / 2], 1))
        self.p = np.concatenate(p)
        n, t = self.SIDES, []
        for i in range(len(rows) - 1):
            for j in range(n):
                q = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
                t += [[q[0], q[2], q[1]], [q[1], q[2], q[3]]]
        self.tris, self.rows, self.first = np.array(t), rows, np.arange(n)
        if eyes.human:
            self.clear(body, tall)
        self.up = self.p * (1, -1, 1) + (0, body.sole, 0)
        self.share, self.sole = np.zeros(len(self.p)), body.sole

    def clear(self, body, tall):
        """Nothing of the hips and legs under it stands out of it, between the front and the side of the figure."""
        middle = (self.p[self.first, 2].min() + self.p[self.first, 2].max()) / 2
        e = edges_of(body.tris[(body.share[body.tris] < .5).all(1)])
        a, b = body.p[e].transpose(1, 0, 2)
        steps = np.linspace(0, 1, 5)[:, None, None]
        q = (a + (b - a) * steps).reshape(-1, 3)
        turn, far = np.arctan2(q[:, 0], q[:, 2] - middle), np.hypot(q[:, 0], q[:, 2] - middle)
        gap, wide = self.rows[1] - self.rows[0], 2 * np.pi / self.SIDES
        for i in range(len(self.p)):
            x, y, z = self.p[i]
            at, r = np.arctan2(x, z - middle), np.hypot(x, z - middle)
            close = (np.abs(q[:, 1] - y) < gap) & (np.abs((turn - at + np.pi) % (2 * np.pi) - np.pi) < wide)
            if close.any() and (want := far[close].max() + .004 * tall) > r:
                self.p[i, 0], self.p[i, 2] = np.sin(at) * want, middle + np.cos(at) * want


class Garment:
    """One piece of clothing: a part of the body's surface, pushed out to the edge of the figure in the pictures."""
    def __init__(self, cut, which, skin, body, reach, limbs, thick, under=None):
        """which: its label; limbs: see Reach; thick: how far it stays off the skin at least; under: between these rows
        it is under a skirt."""
        mine = cut.label == which
        if not reach:       # no threads of it over places where there is nothing
            mine &= np.mean([cut.seen(cut.home, .6 * cut.w[:, i] + .4 * cut.w.mean(1)) == which for i in range(3)], 0) > .5
        used, t = np.unique(cut.t[mine], return_inverse=True)
        self.t = t = t.reshape(-1, 3)
        self.home, self.w = cut.home[mine], cut.w[mine]
        n = len(used)
        first = np.zeros(n, int)
        first[t.ravel()] = np.arange(t.size)
        tri, w = np.repeat(self.home, 3)[first], self.w.reshape(-1, 3)[first]
        corners = skin.net.tris[tri]
        at = lambda v: (v[corners] * w[..., None]).sum(1) if v.ndim > 1 else (v[corners] * w).sum(1)
        self.up, self.share, bare = at(body.up), at(body.share), at(body.p)
        out = at(normals(body.p, body.tris))
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        limb = limbs[corners[np.arange(n), w.argmax(1)]]
        self.leg = (limb == 1) | (limb == 2)
        # The border's corners are measured a little inside, where only this piece is seen
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        e, count = np.unique(e, axis=0, return_counts=True)
        rim = np.zeros(n, bool)
        rim[e[count == 1]] = True
        middle, many = np.zeros((n, 3)), np.zeros(n)
        for i in range(3):
            np.add.at(middle, t[:, i], bare[t].mean(1))
            np.add.at(many, t[:, i], 1)
        inside = middle / many[:, None] - bare
        inside -= (inside * out).sum(1, keepdims=True) * out
        inside *= (.006 * skin.tall / np.maximum(np.linalg.norm(inside, axis=1), 1e-6))[:, None]
        q = bare + np.where(rim[:, None], inside, 0)
        self.d = np.zeros(n)
        if reach:           # else it is a surface that has its size already
            found = reach.measured(q, out, limb)
            # Beside bare skin the cloth of the trunk lies on it: the edge of the figure there is that of a bow or a
            # pendant. Only collars and hoods, above the shoulders, stand off if a picture shows it
            on_skin = np.isin(used, cut.t[cut.label == 0]) & (limb == 0)
            measured = np.zeros(n, bool)
            measured[[i for i, _, _ in found]] = True
            on_skin &= ~measured | (bare[:, 1] > body.marks[0][1] + body.sole - body.foot)
            self.d = np.maximum(reach.spread(bare, t, found + [(i, thick, HOLDS) for i in np.nonzero(on_skin)[0]], rest=thick), thick)
        self.human = bool(reach) and reach.eyes.human
        if self.human:
            self.d = self.closed(t, bare, limb, rim & np.isin(used, cut.t[cut.label == 0]), body, skin.tall, thick)
        self.free = bare + out * self.d[:, None]        # as it were without a skirt over it
        if under:
            y, soft = bare[:, 1], .01 * skin.tall
            self.d += (thick - self.d) * np.clip((y - under[0]) / soft, 0, 1) * np.clip((under[1] - y) / soft, 0, 1)
        if getattr(body, "along", None):    # a glove goes round every finger of the hand it is on
            t = (np.abs(self.up[:, 0]) - body.along[0]) / (body.along[1] - body.along[0]) * (limb >= 10)
            self.d = np.minimum(self.d, np.interp(t, [0, .1, .2, .35], [1, .012, .004, SNUG]) * skin.tall)
        self.bare, self.out, self.rim = bare, out, rim
        self.p = bare + out * self.d[:, None]
        if self.human:
            self.p += self.straight(self.t, e[count == 1][np.isin(used[e[count == 1]], cut.t[cut.label == 0]).all(1)], skin.tall)
        self.into = inside / (.006 * skin.tall) * np.isin(used, cut.t[cut.label == 0])[:, None]
        self.edge(body, thick)

    def straight(self, t, ends, tall, turns=8):
        """How far to move the corners along its ends for them to run without teeth: along the skin, and never past
        the corners behind them."""
        n = len(self.bare)
        a, b = np.concatenate([ends, ends[:, ::-1]]).T
        many, x = np.bincount(a, minlength=n), self.bare.copy()
        on = many == 2
        for _ in range(turns):
            mean = np.stack([np.bincount(a, x[b, i], n) for i in range(3)], 1) / np.maximum(many, 1)[:, None]
            x[on] += .5 * (mean - x)[on]
        move = x - self.bare
        move -= (move * self.out).sum(1, keepdims=True) * self.out
        e = edges_of(t)
        e = e[on[e[:, 0]] != on[e[:, 1]]]
        room = np.full(n, .012 * tall)
        long = .5 * np.linalg.norm(self.bare[e[:, 0]] - self.bare[e[:, 1]], axis=1)
        for i in (0, 1):
            np.minimum.at(room, e[:, i], long)
        size = np.linalg.norm(move, axis=1)
        return move * np.minimum(1, room / np.maximum(size, 1e-9))[:, None]

    def closed(self, t, bare, limb, rim, body, tall, thick):
        """How far off the skin it is, with its ends lying on it as they do on real people: a band is as tight all round
        the arm as it is on its tightest side (what hangs from it is not the band), a collar lies on the neck."""
        d, root = self.d.copy(), linked(t, len(self.d))
        e = edges_of(t)
        long = np.linalg.norm(bare[e[:, 0]] - bare[e[:, 1]], axis=1)
        most = np.where(rim & (limb >= 10), STANDS, np.inf) * tall
        neck = body.marks[0][1] + body.sole - body.foot
        most[rim & (limb == 0) & (bare[:, 1] < neck)] = CLINGS * tall
        for _ in range(60):             # from there on it rises gently
            new = most.copy()
            np.minimum.at(new, e[:, 0], most[e[:, 1]] + .5 * long)
            np.minimum.at(new, e[:, 1], most[e[:, 0]] + .5 * long)
            if np.array_equal(new, most):
                break
            most = new
        d = np.minimum(d, most)
        for r in np.unique(root):
            q = root == r
            if (limb[q] >= 10).all() and np.ptp(np.abs(self.up[q, 0])) < BAND * tall:
                d[q] = np.clip(np.percentile(d[q], 20), thick, CLINGS * tall)
        return np.maximum(d, thick)

    def edge(self, body, thick):
        """Turns the borders in to the skin: a cloth has a thickness."""
        t = self.t
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        code = np.sort(e, 1) @ (len(self.p), 1)
        _, first, count = np.unique(code, return_index=True, return_counts=True)
        open_ = e[first[count == 1]]
        inner = np.unique(open_)
        new = np.full(len(self.p), -1)
        new[inner] = len(self.p) + np.arange(len(inner))
        lies = self.bare[inner] - self.out[inner] * thick * .5
        if self.human:          # what stands off goes back under itself: seen from the side it ends in its hem
            lies = lies + self.p[inner] - self.bare[inner] - self.out[inner] * self.d[inner][:, None]
            lies = lies + self.into[inner] * np.maximum(self.d[inner] - thick, 0)[:, None]
        self.p = np.concatenate([self.p, lies])
        for name in ("up", "share", "bare", "out", "leg"):
            v = getattr(self, name)
            setattr(self, name, np.concatenate([v, v[inner]]))
        a, b = open_.T
        self.skirt, self.sides = len(t), len(open_)         # after so many the triangles are of the turned-in border, two for every edge
        self.t = np.concatenate([t, np.stack([b, a, new[a]], 1), np.stack([b, new[a], new[b]], 1)])
        self.twin = np.arange(len(self.p))
        self.twin[new[inner]] = inner

    def joined(self, above, tube, tall):
        """Lets a skirt begin as wide all round as what it comes out from under: `above`, the garments on the trunk."""
        middle = (tube.p[tube.first, 2].min() + tube.p[tube.first, 2].max()) / 2
        turn = lambda q: np.arctan2(q[:, 0], q[:, 2] - middle)
        round_ = np.linspace(-np.pi, np.pi, 73)

        def far(y):
            """How far from the middle the garments reach at a row, all round."""
            out = []
            for g in above:
                a, b = g.free[edges_of(g.t[:g.skirt])].transpose(1, 0, 2)
                on = (a[:, 1] - y) * (b[:, 1] - y) < 0
                s = (y - a[on, 1:2]) / (b[on, 1:2] - a[on, 1:2])
                out.append(a[on] + (b[on] - a[on]) * s)
            q = np.concatenate(out)
            at, r = turn(q), np.hypot(q[:, 0], q[:, 2] - middle)
            k = np.digitize(at, round_) - 1
            most = np.array([r[k == i].max() if (k == i).any() else np.nan for i in range(72)])
            ok = np.isfinite(most)
            return np.interp(np.arange(72), np.nonzero(ok)[0], most[ok], period=72) if ok.sum() > 24 else None
        size, top, last = [], tube.rows[0], None
        for y in tube.rows:
            new = far(y - .001 * tall) if y < top + .03 * tall else None
            last = last if new is None else new
            if last is None:
                return
            size.append(last)
        middles = (round_[1:] + round_[:-1]) / 2
        shift = []
        for y, r in zip(tube.rows, size):
            ring = np.abs(tube.p[:, 1] - y) < 1e-6
            q = tube.p[ring]
            now, want = np.hypot(q[:, 0], q[:, 2] - middle), np.interp(turn(q), middles, r, period=2 * np.pi)
            s = np.clip((y - top) / (.12 * tall), 0, 1)
            new = now + (want - now) * (1 - s * s * (3 - 2 * s))
            if y > top and y < top + .03 * tall:
                new = np.maximum(new, want + .002 * tall)
            shift.append(np.interp(middles, *(v[np.argsort(turn(q))] for v in (turn(q), new - now)), period=2 * np.pi))
        shift, at = np.array(shift), turn(self.p)
        k = np.clip(np.searchsorted(tube.rows, self.bare[:, 1]) - 1, 0, len(tube.rows) - 2)
        s = np.clip((self.bare[:, 1] - tube.rows[k]) / (tube.rows[k + 1] - tube.rows[k]), 0, 1)
        i = np.interp(at, middles, np.arange(72.))
        lo, hi = np.floor(i).astype(int), np.minimum(np.floor(i).astype(int) + 1, 71)
        level = lambda j: shift[j, lo] + (shift[j, hi] - shift[j, lo]) * (i - lo)
        move = level(k) * (1 - s) + level(k + 1) * s
        self.p[:, 0] += np.sin(at) * move
        self.p[:, 2] += np.cos(at) * move

    def lined(self):
        """An inner side, for what does not lie on the body."""
        n = len(self.p)
        self.p = np.concatenate([self.p, self.p - self.out * .8])
        for name in ("up", "share", "bare", "out", "leg"):
            v = getattr(self, name)
            setattr(self, name, np.concatenate([v, v]))
        t = self.t[:self.skirt]
        self.t = np.concatenate([self.t, t[:, ::-1] + n])
        self.twin = np.concatenate([self.twin, self.twin])

    def level(self, body):
        """Where its corners are on the body as it is built, in the frame of that."""
        from pose import down
        move = self.p - self.bare
        turn = [down(m, body.foot, body.joint)[0] for m in (body.marks[:2], body.marks[1:3])]
        far = np.linalg.norm(body.marks[1] - body.marks[0])
        past = np.clip((np.abs(self.up[:, 0]) - body.joint[0] - far + 8) / 16, 0, 1)[:, None, None]
        side = np.where(self.up[:, 0] < 0, -1, 1)
        t = self.share[:, None, None]
        m = (1 - t) * np.eye(2) + t * ((1 - past) * turn[0] + past * turn[1])
        v = np.stack([move[:, 0] * side, -move[:, 1]], 1)
        v = np.linalg.solve(m, v[..., None])[..., 0]
        return self.up + np.stack([v[:, 0] * side, v[:, 1], move[:, 2]], 1)

    def rounded(self, x, t, n, turns=5):
        """The way the surface looks at its corners, evened out over their neighbours."""
        size = np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1)[:, None]
        v = np.zeros((len(x), 3))
        for i in range(3):
            np.add.at(v, t[:, i], n * size)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        a, b = edges_of(t).T
        for _ in range(turns):
            new = v.copy()
            np.add.at(new, a, v[b])
            np.add.at(new, b, v[a])
            v = new / np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-9)
        return v

    def painted(self, skin, seen):
        """(its picture, linear; the corners of every triangle in it, in pixels)"""
        x, t = self.p, self.t[:self.skirt]
        n = -np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        uv = laid(x, t, n)
        who, share = np.full((SIZE, SIZE), -1), np.zeros((SIZE, SIZE, 3))
        for i, ((X, Y)) in enumerate(uv.transpose(0, 2, 1)):
            d = (X[1] - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (Y[1] - Y[0])
            if abs(d) < 1e-9:
                continue
            u0, u1 = max(int(X.min() - 1), 0), min(int(X.max()) + 2, SIZE)
            v0, v1 = max(int(Y.min() - 1), 0), min(int(Y.max()) + 2, SIZE)
            gx, gy = np.arange(u0, u1) + .5, (np.arange(v0, v1) + .5)[:, None]
            a = ((gx - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (gy - Y[0])) / d
            b = ((X[1] - X[0]) * (gy - Y[0]) - (gx - X[0]) * (Y[1] - Y[0])) / d
            on = (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)
            who[v0:v1, u0:u1][on] = i
            share[v0:v1, u0:u1][on] = np.stack([1 - a - b, a, b], -1)[on]
        on, colour = who >= 0, np.zeros((SIZE, SIZE, 3))
        f, w = who[on], share[on]
        p = (x[t[f]] * w[..., None]).sum(1)
        m = (n[f] + 0) if len(f) else n[:0]
        if skin.eyes.human and len(f):          # which picture looks best at a place goes by the shape at large, not by every fold
            m = (self.rounded(x, t, n)[t[f]] * w[..., None]).sum(1)
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        place = skin.net.nearest(self.home[f], (self.w[f] * w[..., None]).sum(1))
        total, weight = np.zeros((len(p), 3)), np.zeros(len(p))
        hidden, pale = np.zeros(len(p), bool), None
        if not skin.eyes.human and len(place):
            pale = skin.cloth & skin.skinlike(skin.whole)
            pale = pale if pale[place].mean() < BLOT[2] else None       # else the cloth itself has the colour of skin
        for name, face, ok, r, c in seen.at(p, m, self.leg[t[f, 0]], self.share[t[f, 0]] > .5):
            v = skin.eyes.views[name]
            g = np.where(ok, np.maximum(face, 0) ** 6, 0)
            if pale is not None:            # an arm before the cloth hides it
                hides = skin.flesh(name)[r, c]
                hidden |= hides & (g > PLAINLY ** 6)
                g = np.where(hides, 0, g)
            total += g[:, None] * v["light"][r, c]
            weight += g
        shown = (weight > PLAINLY ** 6) & ~skin.tinged[place]
        total /= np.maximum(weight, 1e-12)[:, None]
        total = np.where(shown[:, None], total, skin.whole[place])
        if pale is not None:         # likewise below: skin that the picture shows beside a hem
            patch = skin.widened(pale & ~skin.widened(~pale, BLOT[1]), BLOT[1] + 1)         # (a thin trim of such a colour is none)
            q = skin.skinlike(total) & (patch | skin.widened(~skin.cloth, BLOT[1]))[place] | hidden & ~shown
            lost = np.zeros(len(pale), bool)
            lost[place[hidden & ~shown]] = True
            total[q] = skin.carried(skin.whole, skin.cloth & ~pale & ~skin.widened(lost, 1))[place[q]]
        if skin.eyes.human:     # a hem that ends a little too low has the cloth's colour, not that of the skin the picture shows there
            like_skin = lambda c: dimmed(screen(c), skin.shades) < BARE[0] + 2 * BARE[1]
            sure = skin.cloth & ~like_skin(skin.whole)
            if sure.any():
                q = skin.limb[place] & like_skin(total)
                most = np.bincount(f, q, len(t)) > .5 * np.bincount(f, minlength=len(t))      # and no specks are left in it
                q |= most[f] & skin.limb[place]
                plain = skin.carried(skin.whole, sure)
                total[q] = plain[place[q]]
                # A chest painted on it stays, with what hangs there
                chest = skin.cloth & ~skin.limb & like_skin(skin.whole)
                root = linked(skin.net.small[chest[skin.net.small].all(1)], len(chest))
                chest &= np.bincount(root[chest], skin.area[chest], len(chest))[root] > (ISLE * skin.tall) ** 2
                free = ~skin.widened(chest, 4)[place]
                # No picture looks down on the shoulders: what the views show there from their edge is smeared
                near_, high = skin.widened(~skin.cloth, 4), skin.p[:, 1] < getattr(skin.body, "nape", -9e9)
                up = -skin.n[:, 1] > .7
                inner = sure & ~near_ & ~chest
                best = inner & ~up & (skin.squarely > .6) & ~skin.pit
                hue = lambda c: c / np.maximum(c.sum(-1, keepdims=True), 1e-6)
                far = np.linalg.norm(hue(total) - np.median(hue(linear(skin.shades)), 0), axis=1)
                root = linked(skin.net.small[skin.cloth[skin.net.small].all(1)], len(near_))
                wide = np.isin(root, np.unique(root[inner]))        # (a narrow band is all end)
                if best.any():
                    q = up[place] & (skin.p[place, 1] < getattr(skin.body, "pit", (-9e9,))[0]) & free & (~skin.arm[place] | (far < TINGE[0]) & wide[place])
                    q |= skin.pit[place] & free & (far < TINGE[2])
                    total[q] = skin.carried(skin.whole, best, skin.cloth)[place[q]]
                    # The ends are as the rest of it, without the outline that is drawn there and the shadow
                    clean, flesh = skin.carried(skin.whole, inner, skin.cloth), np.median(hue(linear(skin.shades)), 0)
                    off = lambda c: np.linalg.norm(hue(c) - flesh, axis=1)
                    limit = np.clip(.6 * off(clean), *TINGE[:2])
                    fair = sure & near_ & ~chest & (off(skin.whole) > limit) & (skin.whole.sum(1) > .6 * clean.sum(1))
                    clean, much = skin.carried(skin.whole, inner | fair, skin.cloth), limit[place]
                    q = (near_ & wide & (high | skin.limb | skin.loose))[place] & free & ((far < much) | (total.sum(1) < .4 * clean[place].sum(1)))
                    total[q] = clean[place[q]]
        colour[on] = total
        inside = {}             # the turned-in border has the colour a little inside of the triangle at it
        for f, at in zip(t.tolist(), uv):
            for i in range(3):
                inside[frozenset((f[i], f[i - 1]))] = {f[j]: .5 * at[j] + .5 * at.mean(0) for j in (i, i - 1)}
        ends = self.t[self.skirt:self.skirt + self.sides, :2].tolist()
        rest = [[inside[frozenset(ends[k % self.sides])][int(self.twin[v])] for v in f]
                for k, f in enumerate(self.t[self.skirt:self.skirt + 2 * self.sides])]
        if len(self.t) > self.skirt + 2 * self.sides:           # an inner side, see lined()
            rest += list(uv[:, ::-1])
        return filled(colour, on, 40), np.concatenate([uv, np.array(rest).reshape(-1, 3, 2)])


def linked(tris, count):
    """The number of the piece every corner belongs to."""
    root, e = np.arange(count), edges_of(tris)
    while True:
        low, new = np.minimum(root[e[:, 0]], root[e[:, 1]]), root.copy()
        np.minimum.at(new, e[:, 0], low)
        np.minimum.at(new, e[:, 1], low)
        new = new[new]
        if (new == root).all():
            return root
        root = new


class Clothes:
    """All of a character's clothes. `made`: [(name, garment, what it was painted from)]"""
    def __init__(self, known, project, marks, height, sole, shades, flipped):
        self.shades = shades
        eyes = self.eyes = Eyes(known, 1 if flipped else -1)
        body = self.body = Body(project, marks, height, sole)
        up = sole - marks.row("sole")
        row = lambda k: marks.row(k) + up
        self.chin = row("chin")
        body.nape = row("neck") + .8 * (row("shoulder") - row("neck"))
        tall = self.tall = sole - known["rows"]["crown"]
        body.pit = row("shoulder"), row("armpit") + .07 * tall
        p, arm = body.p, body.share > .5
        limbs = np.where(arm, 10 + (p[:, 0] > 0), 0)
        leg = ~arm & (p[:, 1] > row("crotch") + 2)
        limbs[leg] = 1 + (p[leg, 0] > 0)
        self.arms = p, body.tris[arm[body.tris].all(1)]
        reach = self.reach = Reach(eyes, body, limbs, .07 * tall)
        n = normals(p, body.tris)
        reach.sleeves(body, limbs)
        head = ~arm & (p[:, 1] < row("chin"))
        found = [q for q in reach.measured(p, n, limbs) if not head[q[0]]] + [(i, 0., 9.) for i in np.nonzero(head)[0]]
        d = reach.spread(p, body.tris, found)
        if eyes.human:          # beside the neck the figure ends where the shoulders do: that is not how wide the neck is
            neck = ~arm & (p[:, 1] < body.nape) & (np.abs(n[:, 1]) < .5)
            d[neck] = np.minimum(d[neck], .006 * tall)
        P = p + n * np.maximum(d, 1)[:, None]
        keep = (p[body.tris, 1].max(1) > row("chin") + .004 * tall) | arm[body.tris].all(1)
        long = np.cumsum([np.linalg.norm(b - a) for a, b in zip(body.marks, body.marks[1:])])
        past = np.abs(body.up[:, 0]) - body.joint[0]
        body.along = body.joint[0] + long[1], body.joint[0] + long[2]          # where the hand begins and ends on the level arm
        ends = arm & (past > long[1] + .12 * (long[2] - long[1])) | (p[:, 1] > row("ankle") + .3 * (sole - row("ankle")))
        tips = arm & (past > long[1] + .35 * (long[2] - long[1]))
        skin = self.skin = Skin(eyes, body, P, d, shades, keep, tall, ends + 1. * tips, limbs, self.arms)
        self.made, thick = [], THICK * tall
        self.nothing = skin.area[skin.cloth].sum() < LITTLE * skin.area.sum()
        if self.nothing:
            return
        label = skin.cloth.astype(int)
        skirt, full = self.skirt(row("crotch"), skin), False
        if eyes.human and skirt is not None:            # (wide trousers whose legs hang together are none)
            f = eyes.views["front"]
            wide = lambda y: np.ptp(np.nonzero(f["on"][min(int(y / f["k"]), len(f["on"]) - 1)])[0])
            full = wide(skirt[2] - .02 * tall) > 1.25 * wide(skirt[2] + .03 * tall)
        if skirt is not None:
            hidden = (skin.p[:, 1] > row("crotch") - .005 * tall) & (skin.p[:, 1] < skirt[2]) & (skin.leg | full & ~skin.arm & (skin.p[:, 1] > row("crotch") + .005 * tall)) & (label > 0)
            root = linked(skin.net.small[label[skin.net.small].all(1)], len(label))        # what hangs together with the trunk's
            upper = np.unique(root[(label > 0) & ~skin.leg & (skin.p[:, 1] > row("crotch") - .1 * tall) & (skin.p[:, 1] < row("crotch"))])
            label[self.covered(skin, hidden & np.isin(root, upper), skirt[0], skirt[3])] = 0
            if eyes.human:              # no slits are left between it and what goes on below it
                q = skin.leg & (np.abs(skin.p[:, 1] - skirt[2]) < .07 * tall) & (label == 0)
                label[q & ~skin.widened(~skin.widened(label > 0, 7), 7)] = 1
        rings = self.bands(skin, label) if eyes.human else ()
        under = None
        if eyes.human and skirt is not None:
            under = skirt[0].body.rows[0] + .02 * tall, 9e9 if full else skirt[2]
        if full:                                        # nothing hangs out from under a skirt but what goes on below it
            leg = skin.leg & (skin.p[:, 1] > row("crotch"))
            edge, below = (leg & (skin.p[:, 1] > skirt[2] + a * tall) & (skin.p[:, 1] < skirt[2] + b * tall) for a, b in ((-1, .05), (.05, .1)))
            if below.any() and (label[below] > 0).mean() < .3:
                label[edge] = 0
        self.split = self.parted(skin, label, row)
        if self.split:
            label[(label > 0) & (skin.p[:, 1] > self.split) & (skin.net.of(body.share) < .5)] = 2
        cut = Cut(skin.net, label, p, (FINE if eyes.human else LEAST) * tall, rings, body.up)
        if eyes.human:
            cut.mended((ISLE * tall) ** 2)
        for k in np.unique(label[label > 0]):
            self.made.append((("Top", "Bottom")[k - 1] if self.split else "Suit", Garment(cut, k, skin, body, reach, limbs, thick, under), skin))
        if skirt is not None:
            if eyes.human:
                skirt[1].joined([g for _, g, _ in self.made], skirt[0].body, tall)
            self.made.append(("Skirt", skirt[1], skirt[0]))
        # What hides what, once all of it is on
        first, points, tris, legs = 0, [], [], []
        for _, g, _ in self.made:
            points.append(g.p)
            tris.append(g.t + first)
            legs.append(g.leg[g.t].all(1))
            first += len(g.p)
        self.seen = Seen(eyes, np.concatenate(points), np.concatenate(tris), np.concatenate(legs), self.arms, .006 * tall)

    def bands(self, skin, label):
        """What goes round an arm between bare skin: [(side, from, to, 1)], even all round. Out of the labels it goes:
        its ends, a knot, and gaps where no picture shows it."""
        up, out = skin.net.of(self.body.up), []
        self.unlink(skin, label, up)
        root = linked(skin.net.small[label[skin.net.small].all(1)], len(label))
        for side in (-1, 1):
            arm = skin.arm & (up[:, 0] * side > 0)
            for r in np.unique(root[arm & (label > 0)]):
                m = (root == r) & (label > 0)
                x = np.abs(up[:, 0])
                if not arm[m].all() or np.ptp(x[m]) > BAND * self.tall or np.ptp(x[m]) < 1:
                    continue
                near_ = arm & (np.abs(x - np.median(x[m])) < .03 * self.tall)
                c = up - (up[near_].min(0) + up[near_].max(0)) / 2
                part = (np.degrees(np.arctan2(c[:, 1], c[:, 2])) // 20).astype(int)
                ends = np.array([(x[m & (part == k)].min(), x[m & (part == k)].max()) for k in np.unique(part[m])])
                if len(ends) < 9:
                    continue
                step = np.diff(np.unique(np.round(x[near_])))
                a, b = np.median(ends, 0) + np.array([-.25, .25]) * (np.median(step) if len(step) else 0) + (-.0025 * self.tall, .0025 * self.tall)
                label[m], ring = 0, arm & (x > a) & (x < b)
                skin.cloth[m], skin.cloth[ring], label[ring] = False, True, 1
                out.append((side, a, b, 1))
        if out:
            skin.fill()
        return out

    def unlink(self, skin, label, up, step=.006):
        """Takes away what hangs from a band to the cloth of the trunk (its ends, a shade between the two): slices of
        the arm that are mostly bare, between the trunk and slices that are mostly covered."""
        x, root = np.abs(up[:, 0]), linked(skin.net.small[label[skin.net.small].all(1)], len(label))
        trunk = np.unique(root[(label > 0) & ~skin.arm])
        for side in (-1, 1):
            arm = skin.arm & (up[:, 0] * side > 0)
            k = ((x - x[arm].min()) / (step * self.tall)).astype(int)
            on = np.bincount(k[arm], (label[arm] > 0) * skin.area[arm]) / np.maximum(np.bincount(k[arm], skin.area[arm]), 1e-9)
            full = np.nonzero(on > .6)[0]
            full = full[full * step < SLEEVE]
            if not len(full):
                continue
            bare = np.nonzero(on[:full[-1]] < .4)[0]            # the last bare ones before the outermost cloth
            if not len(bare):
                continue
            last = bare[-1]
            first = last - np.argmin((on[:last + 1] < .4)[::-1]) + 1 if (on[:last + 1] >= .4).any() else 0
            label[arm & (k >= first) & (k <= last) & np.isin(root, trunk)] = 0

    def skirt(self, crotch, skin):
        """(what the pictures show on it, the garment, the row of its hem, where on the tube it is), or None: cloth between the legs, below
        where they part."""
        eyes, tall, f = self.eyes, self.tall, self.eyes.views["front"]
        c = int(round(f["zero"] / f["k"]))
        rows = np.arange(int(crotch / f["k"]), len(f["on"]) - 1)
        shut = f["on"][rows, c - 2:c + 3].all(1)
        n = int(np.argmin(shut)) if not shut.all() else 0
        if n * f["k"] < HANGS * tall:
            return None
        if not eyes.human and all(self.legs(v, crotch + n * f["k"]) > SLIT * tall for k, v in eyes.views.items() if k != "side"):
            return None                                 # short trousers: a thin slit goes up between their legs
        # Trousers go on beside the gap, under a skirt there is something else
        above, beside = f["raw"][rows[n] - int(.012 * tall):rows[n] - 2, c - 3:c + 4].reshape(-1, 3), []
        for y in range(rows[n] + int(.012 * tall), min(rows[n] + int(.03 * tall), len(f["on"]))):
            for way in (-1, 1):
                x = c + way * np.arange(int(.12 * tall))
                on = np.nonzero(f["on"][y, x])[0]
                if len(on):
                    beside.append(f["raw"][y, x[on[0] + 3:on[0] + 9]])
        if not beside or np.median(unlike(np.concatenate(beside), above)) < OTHER and np.median(unlike(np.concatenate(beside), skin.shades)) > BARE[0]:
            return None
        low = crotch + n * f["k"]
        tube = Skirt(eyes, self.body, crotch - .035 * tall, low + .02 * tall, tall)
        zero = np.zeros(len(tube.p))
        seen = Skin(eyes, tube, tube.p, zero, skin.shades, np.ones(len(tube.tris), bool), tall, zero, zero, self.arms, True)
        on = seen.without_threads(seen.without_isles(seen.cloth & (seen.ground == 0)) & (seen.ground == 0))
        root = linked(seen.net.small[on[seen.net.small].all(1)], len(on))
        on &= np.isin(root, np.unique(root[on & (seen.p[:, 1] < crotch)]))
        if on.mean() < .2:
            return None
        cut = Cut(seen.net, on.astype(int), tube.p, LEAST * tall)
        g = Garment(cut, 1, seen, tube, None, np.zeros(len(tube.p), int), THICK * tall)
        g.lined()
        return seen, g, low, on

    def slit(self, v, low):
        """The row where the ground between the legs begins that is seen at the row `low`: thinner than the figure's
        outline tells, a few pixels of the ground's colour or nearly so, with cloth on both sides."""
        raw, c, wide = v["raw"].astype(float), int(round(v["zero"] / v["k"])), max(3, int(.012 * self.tall / v["k"]))
        y, r = min(int(low / v["k"]) + 2, len(raw) - 1), max(2, wide // 3)
        if not (~v["on"]).any():
            return low
        ground, at, top = np.median(raw[~v["on"]], 0), c, y
        while y > 0:
            line = raw[y, at - 2 * wide:at + 2 * wide + 1]
            if len(line) < 4 * wide + 1:
                break
            cloth = np.median(np.r_[line[:wide], line[-wide:]], 0)
            way = ground - cloth
            if np.linalg.norm(way) < 40:        # no legs: the ground is on both sides of the tip of a flap
                break
            share = (line - cloth) @ way / max(way @ way, 1)
            share[np.linalg.norm(line - cloth - share[:, None] * way, axis=1) > .3 * np.linalg.norm(way) + 20] = 0
            near_ = share[2 * wide - r:2 * wide + r + 1]
            if near_.max() < .4:
                if top - y > 2:
                    break
            else:
                at, top = at + int(near_.argmax()) - r, y
            y -= 1
        return (top + .5) * v["k"]

    def legs(self, v, low):
        """How long the legs of short trousers are beside the ground that begins between them, for a view: from the top of
        the slit down to bare skin. 0 if no skin follows soon: then it is a skirt over stockings or trousers; and 0 if no
        slit goes up from there: then it is a skirt or a flap of cloth."""
        top = self.slit(v, low)
        if low - top < .5 * SLIT * self.tall:
            return 0
        raw, c, wide = unspilled(v["a"], v["on"]), int(round(v["zero"] / v["k"])), max(3, int(.01 * self.tall / v["k"]))
        for y in range(int(low / v["k"]) + 1, min(int((low + .15 * self.tall) / v["k"]), len(raw))):
            line, bare = v["on"][y], 0
            if line[c]:                 # (the middle of the figure is not always that of the gap)
                near_ = np.nonzero(~line[c - 2 * wide:c + 2 * wide + 1])[0]
                if not len(near_):
                    continue
                at = c - 2 * wide + near_[np.abs(near_ - 2 * wide).argmin()]
            else:
                at = c
            for way in (-1, 1):
                side = line[at::way]
                first = at + way * int(side.argmax())
                part = raw[y, max(first + (wide // 2 if way > 0 else -2 * wide), 0):][:int(1.5 * wide)]
                bare += len(part) > 0 and unlike_skin(np.median(part, 0), self.shades) < BARE[0]
            if bare == 2:
                return y * v["k"] - top
        return low - top if low - top > 2 * SLIT * self.tall else 0

    def covered(self, skin, places, tube, on):
        """Those of the places on the body that a skirt hides: it is outside of them, and a little further down too."""
        out, far = np.zeros(len(places), bool), (1, 2, 1)
        there = tube.p * far
        for part in np.array_split(np.nonzero(places)[0], places.sum() // 1500 + 1):
            hid = np.ones(len(part), bool)
            for down in (0, .02 * self.tall):
                q = (skin.p[part] + (0, down, 0)) * far
                hid &= on[((q ** 2).sum(1)[:, None] + (there ** 2).sum(1) - 2 * q @ there.T).argmin(1)]
            out[part] = hid
        return out

    def parted(self, skin, label, row):
        """The row where what is worn above ends and something else begins: where the colours change most."""
        y, tall = skin.p[:, 1], self.tall
        use = (label > 0) & (skin.squarely > PLAINLY) & (skin.net.of(self.body.share) < .3)
        lo, hi = row("armpit") + .25 * (row("crotch") - row("armpit")), row("crotch") + .06 * tall
        near_ = use & (y > lo - .1 * tall) & (y < hi + .1 * tall)
        if near_.sum() < 200:
            return None
        _, _, kind = kmeans(feature(skin.colour[near_]), 8)
        y, w, best = y[near_], skin.area[near_], (0, None)
        share = lambda m: np.bincount(kind[m], w[m], 8) / max(w[m].sum(), 1e-9)
        for x in np.arange(lo, hi, .004 * tall):
            a, b = (y > x - .07 * tall) & (y < x), (y > x) & (y < x + .07 * tall)
            if min(w[a].sum(), w[b].sum()) > .2 * w.sum() * .07 * tall / (hi - lo + .2 * tall):
                best = max(best, (np.abs(share(a) - share(b)).sum() / 2, float(x)))
        return best[1] if best[0] > CHANGE else None

    def naked(self, faces):
        """Which faces of the body are bare in the pictures, or some of them: the rest of these is under the clothes."""
        skin, tris = self.skin, self.body.tris
        out = np.zeros(len(tris), bool)
        out[skin.keep] = skin.widened(~skin.cloth, 3)[skin.net.at].any(1)       # (the border itself runs a little beside the places)
        ends = np.cumsum([len(f) - 2 for f in faces])
        return np.logical_and.reduceat(out, np.r_[0, ends[:-1]])

    def overlap(self):
        """How much of the figure below the chin is covered, and nothing beside it, in every view: 0 to 1."""
        out, first, points, tris = {}, len(self.body.p), [self.body.p], [self.body.tris]
        for _, g, _ in self.made:
            points.append(g.p)
            tris.append(g.t + first)
            first += len(g.p)
        p, t = np.concatenate(points), np.concatenate(tris)
        for name, v in self.eyes.views.items():
            r, c = self.eyes.spot(name, p)
            mine = np.isfinite(nearest_surface(c + .5, r + .5, p @ self.eyes.towards(name), t, v["on"].shape))
            use = ((np.arange(len(mine)) + .5) * v["k"] > self.chin)[:, None] & ~v["hair"]
            out[name] = round(float((mine & v["on"] & use).sum() / max(((mine | v["on"]) & use).sum(), 1)), 3)
        return out


def with_hair(bare, masks):
    """The character with the hair made from its pictures, if there is one, for the clothes to go on."""
    from hair_trace import STYLE
    from subject import NAME, OUT
    haired, plain = OUT / f"{NAME}_{STYLE}.lowpoly.json", OUT / f"{NAME}.lowpoly.json"
    under = not masks.bald and haired.exists() and haired.stat().st_mtime >= plain.stat().st_mtime
    return json.loads(haired.read_text("utf8")) if under else bare


def finished(found, bare, masks, outfit, report):
    """Writes the character in a finished outfit that was fitted to its pictures (ready.Worn)."""
    from subject import NAME, OUT
    project = with_hair(bare, masks)
    body, first = project["objects"][0]["mesh"], np.cumsum([0] + [len(f) - 2 for f in project["objects"][0]["mesh"]["faces"]])[:-1]
    shown = np.logical_or.reduceat(found.bare(), first)       # nothing of the plain suit is left where the pictures show skin
    body["regions"] = ["skin" if n and r == "suit" else r for r, n in zip(body["regions"], shown)]
    regions, objects = found.objects(10, outfit, "clothes_")
    project["regions"] += regions
    project["objects"] += objects
    total, over, path = sum(len(o["mesh"]["faces"]) for o in objects), found.overlap(), OUT / f"{NAME}_{outfit}.lowpoly.json"
    path.write_text(json.dumps(project), "utf8")
    report.write_text(json.dumps({"tris": total, "overlap": over, "ready": found.name}), "utf8")
    whole = sum(len(f) - 2 for o in project["objects"] for f in o["mesh"]["faces"])
    print(f"finished clothes fitted to the picture PASS  {total} tris in {len(objects)} pieces  whole character {whole}  {found.name}")
    print("   the figure of the picture is covered: " + "  ".join(f"{v} {n:.3f}" for v, n in over.items()))
    print(f"   {path.name} written")
    return 0


def main():
    import ready
    import sheet
    from facet import Marks
    from hair_trace import NOTHING, masked
    from subject import DATA, NAME, OUT         # the character named on the command line
    outfit = sys.argv[sys.argv.index("--outfit") + 1] if "--outfit" in sys.argv else OUTFIT
    report = OUT / "wear.json"

    def none(why):
        print(why)
        report.write_text(json.dumps({"none": True}), "utf8")
        return NOTHING
    own = sheet.based().get(DATA.get("style"))
    if not DATA.get("dressed") or not own:
        return none("ตัวนี้ปั้นจากรูปที่ไม่มีผมและชุด จึงไม่มีชุดให้ปั้น")
    s, bare, masks = masked(own)
    known, sole = {**masks.known(), "human": own.get("human", False)}, s.rows["sole"]
    if masks.bald:
        for v in known["views"]:
            v["mask"][:] = v["line"][:] = False
    marks, shades = Marks(DATA), s.face.shades()
    found = ready.Scene(known, bare, marks, DATA["height"], sole, shades, s.s.flipped, Eyes(known, 1 if s.s.flipped else -1)).best("wear", DATA["style"], print)
    if found:
        return finished(found, bare, masks, outfit, report)
    clothes = Clothes(known, bare, marks, DATA["height"], sole, shades, s.s.flipped)
    if clothes.nothing:
        return none("ไม่พบชุดในรูป")
    project = with_hair(bare, masks)
    body = project["objects"][0]["mesh"]            # the plain suit of the base stays only where something is worn over it
    body["regions"] = ["skin" if n and q == "suit" else q for q, n in zip(body["regions"], clothes.naked(body["faces"]))]
    total, bad = 0, []
    for i, (name, g, skin) in enumerate(clothes.made):
        p = np.round(g.level(clothes.body) * clothes.body.k, 6)
        image, uv = g.painted(skin, clothes.seen)
        image, uv = png(screen(image)), np.round(uv / SIZE * (1, -1) + (0, 1), 6)
        a, b, c = (p[g.t[:, j]] for j in range(3))
        if not np.isfinite(p).all() or (np.linalg.norm(np.cross(b - a, c - a), axis=1) < 1e-10).mean() > .02:
            bad.append(name)
        # Named by what is in it: LowPoly Studio keeps a picture it has seen under its name
        key, region = f"{NAME}_{outfit}_{name.lower()}_{hashlib.md5(image.encode()).hexdigest()[:8]}", f"clothes_{name.lower()}"
        project["images"][key] = image
        project["regions"].append({"id": region, "name": f"Clothes.{name}", "color": "#ffffff", "tintable": False})
        points, faces = p.ravel().tolist(), g.t.tolist()
        project["objects"].append({
            "id": 10 + i, "name": f"{SLOT[name]}_{outfit}", "color": "#cccccc", "worn": True,
            "position": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1],
            "mesh": {"positions": points, "faces": faces, "regions": [region] * len(faces)},
            "paint": {"image": key, "size": SIZE, "layout": {"positions": points, "faces": faces, "uvs": uv.reshape(len(uv), -1).tolist()}}})
        total += len(faces)
        print(f"   {name:10s} {len(faces):5d} tris")
    path, over = OUT / f"{NAME}_{outfit}.lowpoly.json", clothes.overlap()
    path.write_text(json.dumps(project), "utf8")
    report.write_text(json.dumps({"tris": total, "overlap": over}), "utf8")
    whole = sum(len(f) - 2 for o in project["objects"] for f in o["mesh"]["faces"])
    print(f"clothes from the picture {'FAIL' if bad else 'PASS'}  {total} tris in {len(clothes.made)} pieces  whole character {whole}  {' '.join(bad)}")
    print("   the figure of the picture is covered: " + "  ".join(f"{v} {n:.3f}" for v, n in over.items()))
    print(f"   {path.name} written")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.exit(main())
