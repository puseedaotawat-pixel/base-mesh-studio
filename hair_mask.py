"""Which pixels of a character's pictures are hair (after sheet.py has read them).

Nobody tells the hair's colour. On top of the forehead and behind the ears there can only be hair, or
something worn on it: the colours found there make a first cloud, the colours of the face another. A cut
along the edges in the picture parts the pixels between the two clouds; what hangs together with the top
of the head is hair, and both clouds are made anew from what was found, until hardly a pixel changes.

Everything is measured in pixels of the front view: across from the middle, the row (downwards), and how
far ahead of the side view's zero line. `u` is the distance from the eyes to the chin.
"""
import numpy as np

from hair_pixels import away, cut, drop, joined, kmeans, labels, near, nearest_surface, pool, spread_out
from sheet import closed, feature, opened, soft

BIN = .04               # a box of the colour clouds, in units of sheet.feature
FLOOR = 1.2e-5          # how common a colour is that was never seen
BLOCKS = 22             # blocks of pixels in a unit while the clouds are learned; the last cut is made in pixels
TURNS = 5               # how often the clouds are made anew, at most
BALD = .25, .15         # hair: this share of the place for it is not skin, and so much of the front view (in units, squared)
HARDLY, MOSTLY = .04, .3     # a colour of the head that covers less of the hairline than this is no hair, if another covers so much of it
FEW = 150               # so many places beside the forehead at least, or they tell nothing
HAT = .3                # something worn that hides this share of the place for hair in two views is made with the hair, as one
HANGS = .16, .5         # hair that hangs behind the body is so close to the hair's colours, and by this much closer than to what is worn
BACK = .7               # the back view covers the same pixels as the front view, mirrored, to this share


class Tones:
    """The colours of a view, few enough to be compared one by one."""
    def __init__(self, a):
        q = np.round(np.sqrt(np.clip(soft(a, .7), 0, 255) / 255) * 100).astype(np.int32)
        code, self.at = np.unique(q[..., 0] << 14 | q[..., 1] << 7 | q[..., 2], return_inverse=True)
        self.at = self.at.reshape(a.shape[:2])                      # the number of every pixel's colour
        self.c = (np.stack([code >> 14, code >> 7 & 127, code & 127], 1) / 100) ** 2 * 255
        self.f = feature(self.c)

    def sample(self, m):
        """The colours of some pixels, and how many have each."""
        n = np.bincount(self.at[m], minlength=len(self.c))
        k = n > 0
        return self.f[k], n[k].astype(float)


class View:
    """A view with its measures in pixels of the front view: across (x, or how far ahead) and the row y."""
    def __init__(self, name, g, k, zero, sign=1):
        self.name, self.g, self.k, self.zero, self.sign, self.on = name, g, k, zero, sign, g.on
        self.tone = Tones(g.a)
        self.F = self.tone.f[self.tone.at]
        h, w = g.on.shape
        self.y = np.broadcast_to(((np.arange(h) + .5) * k)[:, None], (h, w))
        self.x = np.broadcast_to(sign * ((np.arange(w) + .5) * k - zero), (h, w))

    def at(self, v):
        """Something known of every colour, for every pixel."""
        return v[self.tone.at]


class Cloud:
    """How common every colour is among some pixels: counted in little boxes of feature space, evened
    out, with a tail towards the dark (shade)."""
    low, shape = None, None

    @classmethod
    def room(cls, samples):
        """Boxes for nearly all the colours there are."""
        f, w = (np.concatenate([q[i] for q in samples]) for i in (0, 1))
        ends = []
        for i in range(3):
            o = np.argsort(f[:, i])
            s = np.cumsum(w[o]) / w.sum()
            ends.append([f[o[np.searchsorted(s, q)], i] for q in (.002, .998)])
        ends = np.array(ends)
        cls.low = ends[:, 0] - 3 * BIN
        cls.shape = tuple(np.ceil((ends[:, 1] - cls.low) / BIN + 4).astype(int))

    def __init__(self, f, w, exact=.5, close=1., wide=2.25, tail=.5, fall=.9):
        size = self.shape
        i = np.ravel_multi_index(tuple(np.clip(np.round((f - self.low) / BIN).astype(int), 0, np.array(size) - 1).T), size)
        h = np.bincount(i, w / max(w.sum(), 1e-9), int(np.prod(size))).reshape(size).astype(np.float32)
        a = self.even(h, close)
        b = self.even(a, np.sqrt(wide ** 2 - close ** 2))
        run, darker = np.zeros(size[:2], np.float32), np.empty_like(h)
        for z in range(size[2] - 1, -1, -1):
            darker[:, :, z] = run
            run = run * fall + b[:, :, z] * (1 - fall)
        self.h = exact * a + (1 - exact) * (b + tail * darker)

    @staticmethod
    def even(h, s):
        r = int(np.ceil(2.5 * s))
        k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2).astype(np.float32)
        k /= k.sum()
        for x in range(3):
            q = np.moveaxis(np.pad(h, [(r, r) if i == x else (0, 0) for i in range(3)]), x, 0)
            n = h.shape[x]
            h = np.moveaxis(sum(c * q[j:j + n] for j, c in enumerate(k)), 0, x)
        return h

    def log(self, f):
        """The logarithm of how common some colours are."""
        q = np.clip((f - self.low) / BIN, 0, np.array(self.shape) - 1.001)
        i = q.astype(int)
        g, o = q - i, 0
        for c in range(8):
            d = np.array([c >> 2, c >> 1 & 1, c & 1])
            o = o + np.where(d, g, 1 - g).prod(1) * self.h[i[:, 0] + d[0], i[:, 1] + d[1], i[:, 2] + d[2]]
        return o


def rare(cloud, f, floor=FLOOR):
    return np.log(cloud.log(f) + floor)


def clearness(c):
    """How much colours tell: hardly anything is left of one in the dark."""
    return np.clip((c.mean(-1) - 8) / 45, .1, 1)


def back_view(s):
    """The figure that is the front view seen from behind, and the column of its middle; None if there is none."""
    best = None
    f, middle = s.f, int(round(s.face.zero))
    for g in s.others:
        k = f.tall / g.tall
        feet = [g.extent(y) for y in range(int(g.tall * .9), g.tall - 1)]
        zero = (min(q[0] for q in feet if q) + max(q[1] for q in feet if q)) / 2
        r = min(middle, f.on.shape[1] - middle)
        rows = np.clip(((np.arange(f.tall) + .5) / k).astype(int), 0, g.tall - 1)
        across = np.floor(zero - (np.arange(-r, r) + .5) / k).astype(int)
        there = (across >= 0) & (across < g.on.shape[1])
        a, b = f.on[:, middle - r:middle + r], g.on[rows][:, np.clip(across, 0, g.on.shape[1] - 1)] & there
        same = (a & b).sum() / max((a | b).sum(), 1)
        if same > BACK and (best is None or same > best[0]):
            best = same, g, round(float(g.x0 + zero), 1) - g.x0
    return best and best[1:]


class Masks:
    """`masks`: the hair of every view of `views`; `cover`: what else is worn there; `hair`: its colours."""
    def __init__(self, s, c, body, tris):
        """s: the pictures as sheet.Sheet read them, after its points(); c: the character's settings;
        body, tris: its bare body, in pixels as above."""
        self.s, self.e, self.c, self.body, self.tris = s, s.face, c, body, tris
        e, u = self.e, s.face.unit
        self.u = u
        head = body[body[:, 1] < e.iris - .2 * u]
        self.half = np.abs(head[head[:, 1] < e.iris - .4 * u][:, 0]).max()
        self.head_back, self.head_front = head[:, 2].min(), head[:, 2].max()
        self.views = [View("front", s.f, 1., e.zero), View("side", s.s, s.k, s.side_zero)]
        if back := back_view(s):
            g, zero = back
            self.views.append(View("back", g, s.f.tall / g.tall, zero * (s.f.tall / g.tall), -1))
        p, side = c["points"], c["views"]["side"]
        self.ear = {k: np.array([abs(q["right"][0] - q["left"][0]) / 2, (q["right"][1] + q["left"][1]) / 2 - s.f.y0,
                                 (q["side"][0] - side["zero"]) * side["facing"] * s.k])
                    for k, q in ((k, p["ear_" + k]) for k in ("top", "outer", "bottom"))}
        self.ear_z = self.ear["top"][2]
        skin = e.shades()
        self.skin = feature(skin[skin.mean(1) > .42 * np.median(skin.mean(1))])
        self.zones()
        self.first()
        self.frames = [self.frame(v, z) for v, z in zip(self.views, self.zone)]
        self.finish(self.learn())

    def zones(self):
        """`zone`: where only hair can be, or what is worn on it: on top of the forehead, and behind the
        ears. `about`: near the head, above the chin."""
        e, u, wide = self.e, self.u, self.half
        top, middle = self.s.rows["crown"], e.iris - .4 * u
        dome = lambda y: wide * np.sqrt(np.clip(1 - ((y - middle) / (middle - top)) ** 2, 0, 1))
        self.zone, self.about = [], []
        t, o, b = (self.ear[n] for n in ("top", "outer", "bottom"))
        y0, y1 = min(t[1], o[1]) - .15 * u, b[1] + .1 * u
        z0, z1 = min(o[2], b[2], t[2]) - .15 * u, max(t[2], b[2]) + .2 * u
        for v in self.views:
            if v.name == "side":
                back, front = self.head_back, self.head_front
                mid, half = (back + front) / 2, (front - back) / 2
                inside = ((v.x - mid) / half) ** 2 + (np.minimum(v.y - middle, 0) / (middle - top)) ** 2 < .92 ** 2
                ear = (v.y > y0) & (v.y < y1) & (v.x > z0) & (v.x < z1)
                behind = (v.x < self.ear_z - .35 * u) & (v.y < e.iris + .2 * u)
                self.zone.append(inside & (v.y > top) & ~ear & ((v.y < e.iris - 1.15 * u) | behind))
                self.about.append((v.y < e.chin) & (v.x < front) & (v.x > back - 1.5 * u))
            else:
                low = e.iris - 1.15 * u if v.name == "front" else e.iris + .2 * u
                ear = (v.y > y0) & (v.y < y1) & (np.abs(v.x) > t[0] - .15 * u)
                self.zone.append((v.y > top) & (v.y < low) & ~ear & (np.abs(v.x) < .9 * dome(np.minimum(v.y, 9e9))))
                self.about.append((v.y < e.chin) & (np.abs(v.x) < 2.2 * wide))

    def first(self):
        """The colours of the zone in a few groups: the hair's is the most common one in all the views that
        is not skin, and those like it."""
        samples = [v.tone.sample(z & v.on) for v, z in zip(self.views, self.zone)]
        samples = [q if len(q[0]) else (np.zeros((1, 3)), np.array([1e-9])) for q in samples]
        f, w = np.concatenate([q[0] for q in samples]), np.concatenate([q[1] / q[1].sum() for q in samples])
        c, share, group = kmeans(f, 12, w)
        ends = np.cumsum([0, *(len(q[0]) for q in samples)])
        per = np.array([np.bincount(group[a:b], w[a:b], len(c)) for a, b in zip(ends, ends[1:])])
        no_skin = near(c, self.skin) > .06
        self.share = float((per * no_skin).sum(1).min())
        first = int(((per.min(0) + .3 * per.mean(0)) * no_skin).argmax())
        # A cap or a scarf may hide more of the head than hair does. Hair grows where the forehead ends
        def like(first):
            kept = {first}
            while new := [i for i in range(len(c)) if i not in kept and share[i] > .01 and no_skin[i]
                          and min(np.linalg.norm(c[i] - c[j]) for j in kept) < .28]:
                kept |= set(new)
            return kept
        kept, edge = like(first), self.hairline(c)
        other = like(int((edge * no_skin).argmax()))
        if edge[list(kept)].sum() < HARDLY and edge[list(other)].sum() > MOSTLY:
            kept = other
        self.groups, self.kept = c, np.array(sorted(kept))

    def hairline(self, groups):
        """What share of the colours right beside the skin of the forehead and the temples each group has."""
        v, e, u = self.views[0], self.e, self.u
        skin = v.on & v.at(near(v.tone.f, self.skin) < .08) & (np.abs(v.x) < .8 * u) & (v.y < e.iris) & (v.y > e.iris - 1.1 * u)
        skin = joined(skin, skin & (np.abs(v.x) < .3 * u) & (v.y > e.iris - .45 * u))
        beside = v.on & ~skin & (away(~skin, .2 * u) < .16 * u) & (v.y < e.iris - .3 * u)
        f, w = v.tone.sample(beside)
        if len(f) < FEW:
            return np.zeros(len(groups))
        far = ((f[:, None] - groups[None]) ** 2).sum(-1)
        w = w * (near(f, self.skin) > np.sqrt(far.min(1)))
        return np.bincount(far.argmin(1), w, len(groups)) / max(w.sum(), 1e-9)

    def frame(self, v, zone):
        """The part of a view in which hair is looked for: what speaks against hair at every place, and
        the weights of its edges in blocks and in pixels."""
        e, u = self.e, self.u
        low = min(int((e.chin + 9 * u) / v.k), len(v.on))
        there = np.nonzero(v.on[:low].any(0))[0]
        close = np.nonzero(np.abs(v.x[0]) < 3.2 * self.half if v.name != "side" else np.ones(v.on.shape[1], bool))[0]
        x0, x1 = max(there[0], close[0]), min(there[-1], close[-1]) + 1
        step = max(1, int(round(u / v.k / BLOCKS)))
        low -= low % step
        x1 -= (x1 - x0) % step
        box = np.s_[:low, x0:x1]
        x, y = v.x[box], v.y[box]
        skin = v.at(near(v.tone.f, self.skin))[box]
        place = np.where(zone[box] & (skin > .1), -1.5, 0.) + np.clip((y - e.chin) / (.3 * u), 0, 1) * .15
        if v.name != "side":
            place += np.clip((np.abs(x) - 2 * self.half) / u, 0, 2)
        if v.name == "front":           # the face
            place += (x / (.8 * u)) ** 2 + ((y - e.iris - .4 * u) / (.75 * u)) ** 2 < 1
        return {"box": box, "step": step, "place": place,
                "fine": self.weights(v, box, 1), "rough": self.weights(v, box, step)}

    def weights(self, v, box, n):
        """What an edge costs between neighbours: little where the colour changes. n: pixels to a side."""
        f = v.F[box]
        h, w = f.shape[:2]
        f = f.reshape(h // n, n, w // n, n, 3).mean((1, 3)) if n > 1 else f
        most = 2. * self.u / v.k / 40 * n
        wx, wy = ((most * (np.exp(-(d ** 2).sum(-1) / (2 * .07 ** 2)) + .03)).astype(np.float32)
                  for d in (f[:, 1:] - f[:, :-1], f[1:] - f[:-1]))
        return {"wx": wx, "wy": wy, "x": np.zeros(f.shape[:2], np.float32),
                "y": (np.zeros(wx.shape, np.float32), np.zeros(wy.shape, np.float32))}

    def behind(self):
        """The pixels of the side view behind the bare body: what hangs there is a tail or a cape."""
        if not hasattr(self, "_behind"):
            v, q = self.views[1], self.body
            seen = nearest_surface((q[:, 2] * v.sign + v.zero) / v.k, q[:, 1] / v.k, q[:, 0], self.tris, v.on.shape)
            seen = np.isfinite(seen)
            first = np.where(seen.any(1), np.where(seen, v.x, 9e9).min(1), 9e9)
            self._behind = v.x < (first - .04 * self.u)[:, None]
        return self._behind

    def learn(self):
        """The hair of every view, as the last cut has it."""
        e, u, views = self.e, self.u, self.views
        Cloud.room([v.tone.sample(v.on & (v.y < e.chin + 9 * u)) for v in views])
        samples = []
        for v, z in zip(views, self.zone):
            f, w = v.tone.sample(z & v.on)
            k = np.isin(((f[:, None] - self.groups[None]) ** 2).sum(-1).argmin(1), self.kept)
            samples.append((f[k], w[k]))
        hair = seed = Cloud(*pool(samples))
        v = views[0]
        f, w = v.tone.sample(v.on & ((v.x / (.75 * u)) ** 2 + ((v.y - e.iris - .3 * u) / (.75 * u)) ** 2 < 1))
        k = near(f, self.skin) < .12
        face = Cloud(np.concatenate([f[k], self.skin]),
                     np.concatenate([w[k] / max(w[k].sum(), 1), np.full(len(self.skin), .5 / len(self.skin))]))
        above = below = surely = face           # what is no hair: beside the head, below it, and known not to be
        more, before, turn = 0., None, 0
        while True:
            last = turn >= TURNS
            found = [self.parted(v, q, hair, face, above, below, surely, more, last) for v, q in zip(views, self.frames)]
            held = [joined(closed(m, max(1, .05 * u / v.k)) & v.on, m & z & (v.y < e.iris)) & m
                    for m, v, z in zip(found, views, self.zone)]
            held = self.follow(held)
            if last:
                return found
            # Surely no hair: what does not hang on the head's hair in the front view
            v = views[0]
            far = v.on & (away(~held[0], .15 * u) >= .1 * u) & (v.y > e.chin - .2 * u) & (v.y < e.chin + 9 * u)
            surely = Cloud(*pool([v.tone.sample(far)]), 1.)
            more = float(np.log(np.clip(far.sum() / max(held[0].sum(), 1), 1, 8)))
            high, top, low = e.iris + .3 * u, [], []
            for v, h in zip(views, held):
                f, w = v.tone.sample(h & (v.y < high))
                k = rare(face, f) < rare(seed, f) + .7
                top.append((f[k], w[k]))
            core = Cloud(*pool(top))
            for v, h in zip(views, held):
                f, w = v.tone.sample(h & (v.y >= high))
                k = np.maximum(rare(surely, f) + more, rare(face, f)) < rare(core, f) + .7
                low.append((f[k], w[k]))
            size = [max(a[1].sum(), 1) for a in top]
            hair = Cloud(*pool(top + low, [1.] * len(top) + [min(.5, b[1].sum() / a) for a, b in zip(size, low)]))
            unseen = lambda f: rare(hair, f) < np.log(5 * FLOOR)
            beside, under = [], [views[0].tone.sample(far)]
            for i, (v, h, a) in enumerate(zip(views, held, self.about)):
                f, w = v.tone.sample(v.on & ~h & (v.y < e.chin) & a)
                beside.append((f[unseen(f)], w[unseen(f)]))
                if i:
                    f, w = v.tone.sample(v.on & ~h & (v.y > e.chin - .2 * u) & (v.y < e.chin + 9 * u))
                    under.append((f[unseen(f)], w[unseen(f)]))
            above, below = Cloud(*pool(beside)), Cloud(*pool(under))
            still = before and sum((a != b).sum() for a, b in zip(held, before)) < .004 * sum(h.sum() for h in held)
            before, turn = held, TURNS if still else turn + 1

    def parted(self, v, q, hair, face, above, below, surely, more, last):
        """The pixels of a view that are rather hair than something else, by a cut along its edges; the cut
        starts from the one before. In blocks of pixels, and the last time in pixels."""
        e, u, f, box = self.e, self.u, v.tone.f, q["box"]
        at, y = v.tone.at[box], v.y[box]
        own, skin, up = rare(hair, f, 1e-6), rare(face, f), rare(above, f)
        down = np.maximum(rare(surely, f) + more, rare(below, f))
        clear = clearness(v.tone.c)
        against = lambda other: (clear * np.clip(other - own, -4, 4))[at]
        t = np.clip((y - e.chin + .35 * u) / (.3 * u), 0, 1)
        c = against(np.maximum(up, skin)) * (1 - t) + against(np.maximum(down, skin)) * t
        hold = np.clip((y - e.chin + .05 * u) / (.35 * u), 0, 1)
        c = np.maximum(c, against(up) - 1.5 * hold - 20 * (hold >= 1))
        if v.name == "side":
            c = np.where(self.behind()[box] & (y > e.chin), against(down), c)
        c = np.where(v.on[box], c + q["place"], 8)
        now, n = q["fine" if last else "rough"], 1 if last else q["step"]
        if n > 1:
            c = c.reshape(c.shape[0] // n, n, c.shape[1] // n, n).sum((1, 3))
        if last and q["step"] > 1:
            r, rough = q["step"], q["rough"]
            finer = lambda a: np.repeat(np.repeat(a, r, 0), r, 1)
            now["x"] = finer(rough["x"]).astype(np.float32)
            now["y"] = (finer(np.pad(rough["y"][0], [(0, 0), (0, 1)], "edge"))[:, :-1].copy(),
                        finer(np.pad(rough["y"][1], [(0, 1), (0, 0)], "edge"))[:-1].copy())
        now["x"], now["y"] = cut(c.astype(np.float32), now["wx"], now["wy"], now["x"], now["y"], 60 if last else 150)
        m, g = np.zeros_like(v.on), now["x"] > .5
        m[box] = np.repeat(np.repeat(g, n, 0), n, 1) if n > 1 else g
        return m & v.on

    def follow(self, held):
        """The hair with what goes on below it in its own hue: the shaded end of a lock or a tail. In the
        side view behind the body; in the back view as low as the side view has it; in front only where the
        hair is far from the skin's hue."""
        e, u = self.e, self.u
        out, low = list(held), e.chin + 3 * u
        for i, v in enumerate(self.views):
            side = v.name == "side"
            there = self.behind() if side else (np.abs(v.x) < 1.7 * self.half) & (v.y < low)
            there = there & (v.y > e.chin + (.4 if v.name != "front" else -.6) * u) & v.on
            if v.name == "front":           # not on the cheeks
                there &= (v.x / (.85 * self.half)) ** 2 + ((v.y - e.iris - .3 * u) / (.8 * u)) ** 2 > 1
            if (held[i] & there).sum() < (.3 * u / v.k) ** 2:
                continue
            ys, xs = np.nonzero(there.any(1))[0], np.nonzero(there.any(0))[0]
            box = np.s_[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
            there, on, at, f = there[box], v.on[box], v.tone.at[box], v.tone.f
            new, r = held[i][box] & there, max(1, .03 * u / v.k)
            here = np.nonzero(np.bincount(at[there], minlength=len(f)))[0]
            # In the back view the hue of what is nearly black counts less: there the side view tells how low it is hair
            skin, clear = near(f, self.skin), clearness(v.tone.c) if v.name == "back" else np.ones(len(f))
            for _ in range(3 if side else 1):
                n = np.bincount(at[new], minlength=len(f))
                own = f[np.argsort(-n)[:min(300, int((n > 0).sum()))]]
                hues = lambda a, b: np.sqrt(((a[:, None, :2] - b[None, :, :2]) ** 2).sum(-1))
                # Hair of nearly the skin's hue in the front view: only what is clearly no skin goes on from it
                far = .2 if v.name == "front" and np.median(hues(own, self.skin).min(1)) < .7 else .1
                like = np.full(len(f), 9.)
                for a in range(0, len(here), 4000):
                    d = f[here[a:a + 4000], None] - own[None]
                    darker = np.where(d[..., 2] < 0, .4, 1)
                    like[here[a:a + 4000]] = np.sqrt((d[..., :2] ** 2).sum(-1) * clear[here[a:a + 4000], None] ** 2
                                                     + (d[..., 2] * darker) ** 2).min(1)
                ok = there & (new | ((like < .22) & (skin > far))[at])
                if side:
                    more = joined(opened(ok, r), new)
                    more = more | ok & (away(~more, r + 2) <= r + 1)
                else:
                    more = spread_out(v.F[box] * np.clip(v.tone.c.mean(1) / 60, .1, 1)[at][..., None], new, ok, .1)
                    if v.name == "back" and low > e.chin + u:       # it hangs: its shaded end may begin at an edge
                        more = more | joined(opened(ok & (more | (clear < 1)[at]), r), more)
                    more = opened(more | new, r) | new
                    more = more | closed(more, .08 * u / v.k) & there & ((like < .4) & (skin > .1))[at]
                if more.sum() > (2.5 if side else 4) * new.sum():
                    break
                size = new.sum()
                new = new | more
                if new.sum() < 1.01 * size:
                    break
            if side:            # small spots at the tail's edge with nothing else beside them
                rest = there & ~new & (like < .6)[at]
                core = opened(rest, r)
                lab = labels(core)
                n = np.bincount(lab.ravel())
                beside = lambda m: np.bincount(lab.ravel(), (core & (away(~m, 2 * r + 3) < 2 * r + 1)).ravel(), len(n))
                good = ((n < .6 * (u / v.k) ** 2) & (beside(new) ** 2 > 2 * n)
                        & (beside(on & ~there & (v.y[box] > e.chin + .5 * u)) == 0))
                good[0] = False
                new = new | rest & (away(~good[lab], 2 * r + 2) <= 2 * r) if good.any() else new
            out[i] = held[i].copy()
            out[i][box] |= new
            if side:
                rows = np.nonzero(new.any(1))[0]
                low = (rows.max() + 1 + ys[0]) * v.k + .1 * u if len(rows) else 0
        return out

    def finish(self, found):
        """Specks go, and what does not hang on the head's hair, unless its twin on the other side does."""
        e, u = self.e, self.u
        self.masks, self.cover = [], []
        for v, m, z, a in zip(self.views, self.follow(found), self.zone, self.about):
            speck = max(6, (.12 * u / v.k) ** 2)
            m = drop(m, speck)
            m = ~drop(~m, speck)
            worn = self.worn(v, m, a)
            if v.name == "front":
                self.no_brows(m)
            bridge = closed(m | worn, max(1, .06 * u / v.k)) & v.on
            keep = joined(bridge, z & m & (v.y < e.iris)) & m
            lab = labels(m & ~keep)
            n = np.bincount(lab.ravel())
            inside = a & (v.x < self.ear_z) if v.name == "side" else (v.y < e.chin + .8 * u) & (np.abs(v.x) < 2.2 * self.half)
            good = (n > (.25 * u / v.k) ** 2) & (np.bincount(lab.ravel(), inside.ravel(), len(n)) > .7 * n)
            good[0] = False
            keep = keep | good[lab]
            if v.name != "side":
                lab = labels(m & ~keep)
                n = np.bincount(lab.ravel())
                other = np.clip(np.round(2 * v.zero / v.k - 1 - np.arange(m.shape[1])).astype(int), 0, m.shape[1] - 1)
                good = np.bincount(lab.ravel(), keep[:, other].ravel(), len(n)) > .4 * n
                good[0] = False
                keep = keep | good[lab]
            self.masks.append(keep)
            self.cover.append(worn)
        self.hanging()
        for v, m in zip(self.views, self.masks):
            v.line = self.points(v, m)
        self.cover = [w & ~m for w, m in zip(self.cover, self.masks)]
        self.hat = sum((w & z & v.on).sum() > HAT * max((z & v.on).sum(), 1) for w, z, v in zip(self.cover, self.zone, self.views)) > 1
        if self.hat:
            for i, (v, m, w) in enumerate(zip(self.views, self.masks, self.cover)):
                r, m = max(1, .06 * u / v.k), m | w
                if v.name == "front":       # beside the temples, down to the ears
                    m = m | joined(v.on & (v.at(near(v.tone.f, self.skin)) > .25) & (np.abs(v.x) > .6 * u) & (v.y < self.ear["top"][1] + .1 * u) | m, m)
                self.masks[i], self.cover[i] = ~drop(~joined(opened(m, r), m), speck) & v.on, np.zeros_like(w)
        samples = [v.tone.sample(m) for v, m in zip(self.views, self.masks) if m.any()]
        self.hair = np.zeros((0, 3))
        if samples:
            c, share, _ = kmeans(np.concatenate([q[0] for q in samples]), 20, np.concatenate([q[1] for q in samples]))
            self.hair = c[share > .004]
        self.bald = self.share < BALD[0] or self.masks[0].sum() < BALD[1] * u * u

    def hanging(self):
        """Long hair seen past the body: in front it comes out behind the arms and the trunk, where nothing joins it to
        the hair of the head. There it is what has the hair's colours and is hair from behind; from the other sides
        what goes on from the hair in its colours. Cloth of nearly the same colours as the hair stays cloth."""
        u, front, self.behind = self.u, self.views[0], False
        if len(self.views) < 3 or not all(m.any() for m in self.masks):
            return
        back, m = self.views[2], self.masks[2]                      # a tail is narrower than the head, and hides behind the body
        wide = lambda a, b: [np.ptp(np.nonzero(q)[0]) for q in m[max(int(a / back.k), 0):int(b / back.k)] if q.any()] or [0]
        if np.median(wide(self.e.chin + .3 * u, self.e.chin + 1.3 * u)) < .9 * max(wide(0, self.e.chin)):
            return
        f, w = (np.concatenate(q) for q in zip(*(v.tone.sample(m) for v, m in zip(self.views, self.masks))))
        c, share, _ = kmeans(f, 20, w)
        hair, q = c[share > .01], self.body
        body = np.isfinite(nearest_surface(q[:, 0] * front.sign + front.zero, q[:, 1], q[:, 2], self.tris, front.on.shape))
        low = front.y > self.e.chin + .3 * u
        f, w = front.tone.sample(front.on & body & low & ~self.masks[0])
        if not len(f):
            return
        c, share, _ = kmeans(f, 20, w)
        worn = c[share > .01]
        for i in (2, 1, 0):
            v, m, below = self.views[i], self.masks[i], self.views[i].y > self.e.chin - .1 * u
            far = near(v.tone.f, hair)
            like = v.on & ~m & v.at((far < HANGS[0]) & (far < HANGS[1] * near(v.tone.f, worn))) & below
            if v.name == "front":
                free = ~body | (v.y < self.e.chin + .25 * u)         # beside the neck: no cloth comes up there
                back = self.views[2]
                r = np.clip((v.y / back.k).astype(int), 0, back.on.shape[0] - 1)
                x = np.clip((v.x * back.sign + back.zero) / back.k, 0, back.on.shape[1] - 1).astype(int)
                like &= free & (away(~self.masks[2], .3 * u)[r, x] < .2 * u)
            elif v.name == "side":          # a brown bag at the hip is no hair
                like &= ~np.isfinite(nearest_surface((q[:, 2] * v.sign + v.zero) / v.k, q[:, 1] / v.k, q[:, 0], self.tris,
                                                     v.on.shape)) | (v.y < self.e.chin + .25 * u)
            more = drop(closed(like | m, max(1, .04 * u / v.k)) & v.on & ~m & below & (free if v.name == "front" else True), (.1 * u / v.k) ** 2)
            if v.name != "front":           # a thin lock beside the others has the ground between them
                lab = labels(more)
                close = np.bincount(lab.ravel(), (away(~m, .3 * u / v.k) < .25 * u / v.k).ravel()) > 0
                close[0] = False
                more = close[lab]
            if v.name == "front":
                self.behind = (more & low).sum() * v.k ** 2 > (.5 * u) ** 2
            self.masks[i] = m | more

    def points(self, v, m):
        """The dark line drawn round the hair, where thin ends of locks went with it: they stand out from the hair m
        against the ground by more than that line is wide."""
        u, a, r = self.u / v.k, v.g.a.astype(float), max(1, .03 * self.u / v.k)
        far, none = away(~m, .7 * u), np.zeros_like(m)
        edge = v.on & ~m & (away(v.on, 3) < 1.5) & (far < .3 * u)
        if edge.sum() < u or not (~v.on).any():
            return none
        line = float(np.median(far[edge]))                      # how wide the line is
        ground, inner = np.median(a[~v.on], 0), a[m]
        dark = np.median(inner[inner.sum(1) <= np.percentile(inner.sum(1), 10)], 0)
        # Its colour, or a mixture of that and the ground's
        d = ground - dark
        t = np.clip((a - dark) @ d / max((d ** 2).sum(), 1), 0, 1)
        like = (np.linalg.norm(a - dark - t[..., None] * d, axis=-1) < 60) & (t < .55)
        like |= np.linalg.norm(a - np.median(inner, 0), axis=-1) < 45
        rim = v.on & ~m & (far < .6 * line) & (away(v.on, .3 * u) < line + 1) & (v.y < self.e.iris)
        if line < max(1.8, .05 * u) or not rim.any() or np.median(a[rim].sum(1)) > .9 * np.median(inner.sum(1)):
            return none                                         # nothing dark is drawn round it, the hair just ends
        skin = opened(v.on & ~m & v.at(near(v.tone.f, self.skin) < .15), r)
        free = v.on & ~m & like & (away(~skin, line + 2) > line + 1)
        free = joined(free | m, m) & ~m
        tips = free & (far > line + max(1, .02 * u)) & (v.y < self.e.chin)
        tips = joined(free & (away(~tips, .3 * u) < line + 2), tips) & (far < .7 * u)
        if not tips.any():
            return none
        tips |= free & (far <= line + 1) & (away(v.on, .4 * u) <= line + 2) & (v.y < self.e.chin)      # and the line itself
        if v.name == "front":           # a lock that hangs down between the eyes, clear of brows and lashes
            dark_there = a.sum(2) < .55 * float(np.median(a[skin].sum(1))) if skin.any() else none
            fringe = v.on & ~m & dark_there & (np.abs(v.x) < .25 * self.u) & (v.y < self.e.iris + .2 * self.u)
            tips |= joined(opened(fringe | m, max(1, .02 * u)) & (fringe | m), m) & fringe
        if v.name != "front":           # on the nape the line runs on along the collar
            tips &= v.y < self.e.chin - .25 * self.u
        return ~drop(~(m | tips), max(6, (.12 * u) ** 2)) & v.on & ~m

    def worn(self, v, m, about):
        """What is neither hair nor skin near the head: a band, a pin, a hat; not the ears, not the face."""
        e, u = self.e, self.u
        skin = v.at(near(v.tone.f, self.skin) < .2)
        rest = v.on & ~m & about
        lab = labels(rest)
        n = np.bincount(lab.ravel())
        bare = np.bincount(lab.ravel(), skin.ravel(), len(n)) > .55 * n
        t, o, b = (self.ear[q] for q in ("top", "outer", "bottom"))
        rows = (v.y > min(t[1], o[1]) - .1 * u) & (v.y < b[1] + .1 * u)
        ear = (rows & (v.x > min(t[2], o[2], b[2]) - .1 * u) & (v.x < max(t[2], b[2]) + .1 * u) if v.name == "side"
               else rows & (np.abs(v.x) > t[0] - .1 * u))
        bare |= np.bincount(lab.ravel(), (ear & skin).ravel(), len(n)) > .02 * u * u / v.k ** 2
        worn = opened(rest & (~skin | ~bare[lab]), max(1, .03 * u / v.k))
        if v.name == "front":
            worn &= (np.abs(v.x) > .95 * u) | (v.y < e.iris - .45 * u)
        elif v.name == "side":
            worn &= (v.x < self.ear_z + .3 * u) | (v.y < e.iris - .45 * u)
        return worn

    def no_brows(self, m):
        """Brows are no hair of the head: where the reader saw them whole they are taken out."""
        e = self.e
        thick = [y1 - y0 for b in e.brows for _, y0, y1 in b]
        usual = np.percentile(thick, 30) if thick else 0
        for sx, b in zip((-1, 1), e.brows):
            for dx, y0, y1 in b:            # a lock that hangs into the brow made it look taller: only its lower part is brow
                c = e.at(sx, dx)
                y0 = max(y0, y1 - usual) if y1 - y0 > 1.6 * usual else y0
                m[max(int(y0) - 1, 0):int(y1) + 2, max(c - 1, 0):c + 2] = False

    def known(self):
        """What hair_views.Views works with: the views with their masks, the bare body, the marks of the head."""
        views = [{"name": v.name, "a": v.g.a.astype(np.float32), "on": v.on, "k": v.k, "zero": v.zero, "sign": v.sign,
                  "top": v.g.y0, "mask": m, "cover": w, "line": v.line} for v, m, w in zip(self.views, self.masks, self.cover)]
        return {"views": views, "body": self.body, "tris": self.tris, "u": self.u, "iris": self.e.iris, "chin": self.e.chin,
                "rows": self.s.rows, "hat": self.hat, "ear": self.ear, "ear_z": self.ear_z, "data": self.c, "hair": self.hair, "skin": self.skin,
                "groups": self.groups, "kept": self.kept, "behind": self.behind,
                "brows": [np.array([(sx * dx, y0, y1) for dx, y0, y1 in b], float).reshape(-1, 3) for sx, b in zip((-1, 1), self.e.brows)]}
