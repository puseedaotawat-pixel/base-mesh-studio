"""The face as the picture has it, written in the words of face_paint.py, for facet.py.

sheet.py has measured where eyes, brows and mouth are. Brows and mouth are dark bands on the
skin, the eyes are fitted by eyes.py. The skin between them stays the model's own, without the
picture's light and shade. What hair hides on one side comes from the other side; brows that it
hides on both sides are thin ones of its own colour where the style has them.
"""
import numpy as np

import eyes
from sheet import ARCH, SKIN, patches, unlike

WHOLE = 0.85        # a brow shorter than this share of the other one is partly hidden
LIP = 0.05          # the line of the mouth is no thicker than this, in units (eyes to chin)
FAINT, THIN = .87, .012     # a line that is lighter than this share of the skin was drawn thinner, and darker, than so small a picture shows it
OTHER = 40          # a colour this far from the ones between two others is no blend of them
GLARE = 0.005       # the light in an eye is large from here on, in squares of the eye's own unit
SHADE = 9           # so much darker than the skin around it is what stands for the nose
ROUGED = .05, .6     # painted cheeks are so much redder than the skin; what is redder still is hair
TALL = 0.42         # an eye of this height, in units, has the size eyes.py begins with
BROW = 0.04         # thickness of a brow that the picture does not show


def even(v):
    """Without the steps of the pixels."""
    v = np.asarray(v, float)
    for _ in range(2):
        v = np.convolve(np.pad(v, 1, "edge"), (.25, .5, .25), "valid")
    return v


class Trace:
    """Both sides are looked at with the middle on the left: `dx` counts outwards."""
    def __init__(self, see):
        self.f, self.e, self.unit, self.k = see.f, see.face, see.face.unit, see.k
        e, u = self.e, self.unit
        self.plain = e.skin[len(e.skin) // 2].mean()
        self.lid = max(q["top"] for q in e.eyes)
        brows = [self.band(sx, np.arange(.06 * u, q["limit"] + .05 * u), self.lid - .36 * u, self.lid + .12 * u, .1) for sx, q in zip((-1, 1), e.eyes)]
        # Low over the eye it is the lashes
        brows = self.found = [b if b is not None and np.median(b[:, 2]) < self.lid - .02 * u else None for b in brows]
        self.brows = self.whole(brows, [0 if b is None else np.ptp(b[:, 0]) for b in brows])
        self.lips = [q for q in (self.band(sx, np.arange(.5, .5 * u), e.mouth - .1 * u, e.mouth + .1 * u, .04, True) for sx in (-1, 1)) if q is not None]

    def whole(self, sides, lengths):
        """What each side shows, or the other one mirrored where hair hides part of it."""
        return [sides[i] if lengths[i] >= WHOLE * lengths[1 - i] else sides[1 - i] for i in (0, 1)]

    def column(self, sx, dx):
        """Brightness down a column, between the pixels' middles."""
        x = self.e.zero + sx * dx - .5
        i = int(np.floor(x))
        return (1 - (x - i)) * self.e.light[:, i] + (x - i) * self.e.light[:, i + 1]

    def band(self, sx, columns, y0, y1, ink, middle=False):
        """The strongest dark band that runs across the columns: rows of (from the middle, first
        row, last row, how much darker), its edges where it is half as dark as at its darkest.
        `middle`: it begins there."""
        u, chains, (y0, y1) = self.unit, [], (int(y0), int(y1))
        reach = int(.17 * u)
        for dx in columns:
            whole = self.column(sx, dx)
            v = whole[y0:y1]
            for i in range(1, len(v) - 1):
                if not v[i - 1] > v[i] <= v[i + 1]:
                    continue
                deep = min(whole[y0 + i - reach:y0 + i].max(), whole[y0 + i + 1:y0 + i + 1 + reach].max()) - v[i]
                if deep < ink * self.plain:
                    continue
                half, a, b = v[i] + deep / 2, y0 + i, y0 + i
                while whole[a] < half:
                    a -= 1
                while whole[b] < half:
                    b += 1
                now = (dx, a + .5 + (whole[a] - half) / max(whole[a] - whole[a + 1], 1e-6),
                       b + .5 - (whole[b] - half) / max(whole[b] - whole[b - 1], 1e-6), deep)
                turn = lambda q: abs(q[1] - now[1]) + abs(q[2] - now[2])
                near = [q for q in chains if 0 < dx - q[-1][0] < .1 * u and turn(q[-1]) < 1.2 * (dx - q[-1][0]) + .03 * u
                        and deep > .45 * np.median([p[3] for p in q])]
                if near:
                    max(near, key=lambda q: sum(p[3] for p in q)).append(now)
                elif not middle or dx < .12 * u:
                    chains.append([now])
        best = max(chains, key=lambda q: sum(p[3] for p in q), default=None)
        if best is None or len(best) < .1 * u:
            return None
        best = np.array(best)
        # Its ends are where it fades, or where it runs into a shadow and grows wide
        thick, r = best[:, 2] - best[:, 1], np.arange(len(best))
        core = slice(len(best) // 5, -(len(best) // 5) or None)
        line = np.polyfit(best[core, 0], thick[core], 1)
        good = (best[:, 3] > .55 * np.median(best[core, 3])) & (thick - np.polyval(line, best[:, 0]) < .3 * np.median(thick[core]) + .01 * u)
        m = len(best) // 2
        first = max([i + 1 for i in r[:m] if not good[i]], default=0)
        last = min([i for i in r[m:] if not good[i]], default=len(best))
        return best[first:last]

    def eye(self, sx, q):
        """One eye by eyes.py: how much of it shows, by how much the drawing misses, its numbers
        and colours, its place (across, down, size, in pixels), and the light in it."""
        f, e, u = self.f, self.e, self.unit
        x0, y0 = np.mean([v["iris"] for v in e.eyes]), (q["top"] + q["bottom"]) / 2
        w = u * max((q["bottom"] - q["top"]) / (TALL * u), 1)           # a larger eye is seen as from closer by
        x, y = np.meshgrid(np.arange(int(.05 * u), int(.8 * w)), np.arange(int(e.iris - .42 * w), int(e.iris + .3 * w)))
        column = np.floor(e.zero + sx * x).astype(int)
        x, c = (column + .5 - e.zero) * sx, f.a[y, column]
        # Below the eye only what lies under the iris: light on the cheek is as pale as the eye's white
        seen = (x < q["limit"] - .02 * u) & (y > q["top"] - .2 * u) & ((y < q["bottom"]) | (x > q["inner"]) & (x < q["iris"] + .12 * w))
        brow = self.brows[(sx + 1) // 2]
        if brow is not None:
            seen &= y > np.interp(x, brow[:, 0], brow[:, 2] + .05 * u)
        else:
            seen &= ~self.strands(x, y, c, q)
        # A large light in the iris is drawn at the end, and no part of the iris's colours
        plain, pale = np.ones(x.shape, bool), patches(e.white[y, column])
        for n in range(1, pale.max() + 1):
            if (spot := pale == n).sum() > GLARE * w ** 2 and (e.light[y, column][grown(spot, 2) & ~spot] < .6 * self.plain).mean() > .8:
                plain &= ~spot
        x, y, c, seen, plain = ((x - x0) / w).ravel(), ((y + .5 - y0) / w).ravel(), c.reshape(-1, 3), seen.ravel(), plain.ravel()
        shows, x, y, c, plain = seen[(np.abs(x) < .3) & (np.abs(y) < .2)].mean(), x[seen], y[seen], c[seen], plain[seen]
        p, k, (across, down, size), miss = eyes.fit(x[plain], y[plain], c[plain])
        spot = eyes.light(p, k, (x - across) / size, (y - down) / size, c)
        return shows, -miss, p, k, (x0 + across * w, y0 + down * w, size * w), spot

    def strands(self, x, y, c, q):
        """Where something hangs beside an eye or over its lid: colours that are neither skin nor lashes nor between them."""
        u = self.unit
        near = c[(np.abs(x - q["iris"]) < .2 * u) & (np.abs(y - (q["top"] + q["bottom"]) / 2) < .22 * u)]
        lash = np.median(near[np.argsort(near.sum(1))][:max(len(near) // 16, 1)], 0)
        skin = np.median(c[unlike(c, self.e.shades()) < SKIN], 0)
        t = np.clip(((c - lash) @ (skin - lash)) / ((skin - lash) @ (skin - lash)), 0, 1)
        off = np.sqrt(((c - lash - t[..., None] * (skin - lash)) ** 2).sum(-1))
        eye = (x > q["inner"] - .09 * u) & (x < q["outer"] + .03 * u) & (y > q["top"] + .04 * u) & (y < q["bottom"] + .05 * u)
        return grown(~eye & (off > OTHER), max(1, round(.03 * u)))


def grown(on, r):
    """A mask and what lies up to r pixels beside it."""
    (h, w), p, n = on.shape, np.pad(on, r), range(2 * r + 1)
    return np.any([p[i:i + h, j:j + w] for i in n for j in n], 0)


def ink(a, e, sx, b):
    """The colour of a band: of the darker half of what lies well inside it."""
    c = []
    for dx, first, last, _ in b:
        m, r = (first + last) / 2, max((last - first) * .22, .3)
        c += [a[int(y), int(e.zero + sx * dx)] for y in np.arange(m - r, m + r + .01, .5)]
    c = np.array(c)
    return np.median(c[np.argsort(c.sum(1))][:max(len(c) // 2, 1)], 0)


def glows(e, skin):
    """Soft colour on a smooth face, as much as the picture has of it: blush on the cheeks, shade
    under the lip: (colour, from the middle, row, its two radii, strength)."""
    u, out = e.unit, []
    red = lambda c: c[0] / max(c[1], 1)
    plain, blush = np.median(e.skin, 0), []
    for sx in (-1, 1):
        x = sorted((e.at(sx, .5 * u), e.at(sx, .75 * u)))
        c = e.f.a[int(e.iris + .28 * u):int(e.iris + .55 * u), x[0]:x[1]].reshape(-1, 3)
        c = c[unlike(c, e.shades()) < SKIN]
        if len(c) > 20:
            blush.append(np.median(c, 0))
    if rouge := painted(e, plain):
        out.append(rouge)
    elif blush:
        strength = min(3 * (red(max(blush, key=lambda c: c.sum())) / red(plain) - 1), .2)
        out.append((skin * (.85, .52, .46), .65 * u, e.iris + .4 * u, .32 * u, .35 * u, strength))
    x = slice(e.at(-1, .13 * u), e.at(1, .13 * u))
    low = e.mouth if not e.gape else e.gape["row"][-1] + .01 * u
    lip, chin = (np.median(e.f.a[int(low + a * u):int(low + b * u), x].reshape(-1, 3), 0) for a, b in ((.05, .13), (.18, .28)))
    shade = skin * (.83, .67, .64)
    out.append((shade, 0, low + .08 * u, .15 * u, .07 * u, min(1.4 * (1 - lip[1] / max(chin[1], 1)) / .33, .45)))
    return [q for q in out if q[-1] > .02]


def painted(e, plain):
    """Cheeks that are painted red, as one glow with the place, the size and the colour they have in the picture, or None."""
    u, red, found = e.unit, lambda c: c[..., 0] / np.maximum(c[..., 1], 1), []
    for sx, q in zip((-1, 1), e.eyes):
        y, x = np.mgrid[int(q["bottom"] + .03 * u):int(e.mouth + .15 * u), e.at(sx, .3 * u):e.at(sx, 1.15 * u):sx]
        c = e.f.a[y, x].astype(float)
        more = red(c) / red(plain) - 1
        more[(c.mean(-1) < .72 * plain.mean()) | (more > ROUGED[1]) | ~e.f.on[y, x]] = 0         # hair, lashes, the line round the cheek
        more = np.where(more > ROUGED[0], more, 0)
        numbers = patches(more > 0)
        best = max(range(1, numbers.max() + 1), key=lambda n: (numbers == n).sum(), default=0)
        w = more * (numbers == best)
        if not best or (w > 0).sum() < .03 * u ** 2:
            return None
        dx, t = (x + .5 - e.zero) * sx, w / w.sum()
        at = (t * dx).sum(), (t * (y + .5)).sum()
        size = [2.6 * np.sqrt((t * (v - m) ** 2).sum()) for v, m in zip((dx, y + .5), at)]
        top = c[w > np.percentile(w[w > 0], 60)]
        found.append((*at, *size, *np.median(top, 0)))
    x, y, rx, ry, *c = np.mean(found, 0)
    if rx < ry or np.mean(c) < .84 * plain.mean():            # the shade beside hair
        return None
    return plain + (np.array(c) - plain) / .7, x, y, rx, ry, .8


def alike(one, other, iris):
    """Whether the lights in both irises are about as large and in the same place of them. If not, one is something
    else, such as the white beside a small iris."""
    small, large = sorted((one[2], other[2]))
    return large < 1.4 * small and np.hypot(one[0] - other[0], one[1] - other[1]) < .5 * iris


def hidden_brow(t, m, lash, smooth):
    """A thin brow along its marks, in the lashes' and the hair's colour in the shade: (colour, its outline)."""
    f, e, u = t.f, t.e, t.unit
    (x0, y0), (x1, y1) = m.at("brow_inner"), m.at("brow_outer")
    s = np.linspace(0, 1, 6 if smooth else 3)
    y, x = y0 + (y1 - y0) * s - ARCH * (x1 - x0) * 4 * s * (1 - s) - f.y0, x0 + (x1 - x0) * s
    c = np.concatenate([f.a[int(b - .15 * u):int(b + .15 * u), e.at(sx, a)] for sx in (-1, 1) for a, b in zip(x, y)])
    c = c[unlike(c, e.shades()) > SKIN]
    half = BROW * u / 2 * (1 - s ** 3)
    return (lash + .6 * np.median(c, 0)) / 2 if len(c) else lash, [*zip(x, y - half), *list(zip(x, y + half))[-2::-1]]


def nose(t):
    """The dot or the bit of shade that stands for the nose: (colour, its outline), or None."""
    f, e, u = t.f, t.e, t.unit
    y, x = np.mgrid[int(e.iris + .1 * u):int((e.gape["row"][0] - .03 * u) if e.gape else e.mouth - .08 * u), e.at(-1, .22 * u):e.at(1, .22 * u) + 1]
    c = f.a[y, x].astype(float)
    dark = (np.median(e.skin, 0) - c).mean(2)
    dark -= np.median(dark)
    numbers, best = patches(dark > SHADE), None
    row = e.profile.nose * t.k
    for n in range(1, numbers.max() + 1):
        part = numbers == n
        if part.sum() < 3 or (part[0] | part[-1]).any() or (part[:, 0] | part[:, -1]).any():        # a strand of hair comes in from outside
            continue
        w = dark * part
        away = (w * (x + .5 - e.zero)).sum() / w.sum(), (w * (y + .5)).sum() / w.sum() - row
        clear = w.sum() * np.exp(-np.square(away).sum() / (.15 * u) ** 2)
        if best is None or clear > best[0]:
            best = clear, w
    if best is None:
        return None
    # Its edge is where it is half as dark as at its darkest
    w = best[1]
    seen = x[0] + .5 - e.zero
    span = seen[(w > np.percentile(w[w > 0], 90) / 2).any(0)]
    if np.ptp(span) > .15 * u and abs(span.mean()) < .1 * u:        # the shade under a round nose: light from one side does not make it one-sided
        w = np.array([(v + np.interp(-seen, seen, v, 0, 0)) / 2 for v in w])
    half = np.percentile(w[w > 0], 90) / 2
    past = lambda i, j, di, dj: (w[i, j] - half) / (w[i, j] - min(w[i + di, j + dj], half))
    rows = np.nonzero((w > half).any(1))[0]
    ends = [(i, *np.nonzero(w[i] > half)[0][[0, -1]]) for i in rows]
    top, low = w[rows[0]].argmax(), w[rows[-1]].argmax()
    edge = [(top, rows[0] - past(rows[0], top, -1, 0)), *[(b + past(i, b, 0, 1), i) for i, _, b in ends],
            (low, rows[-1] + past(rows[-1], low, 1, 0)), *[(a - past(i, a, 0, -1), i) for i, a, _ in ends[::-1]]]
    return c[w > half].mean(0), [(x[0, 0] + .5 - e.zero + a, y[0, 0] + .5 + b) for a, b in edge]


def text(see, skin, smooth, m, facets=True):
    """The shapes, in pixels of the picture. `smooth`: the model's face shades as one surface,
    not in facets, and has room for soft colours. `m`: the marks (facet.Marks). `facets`: they
    show the nose already."""
    t = Trace(see)
    f, e, u = t.f, t.e, t.unit
    colour = lambda c: "#" + "".join(f"{int(round(v)):02x}" for v in np.clip(c, 0, 255))
    middle, out = f.x0 + e.zero, []
    at = lambda dx, y: f"{middle + dx:.1f} {f.y0 + y:.1f}"
    out.append(f"middle {middle:.1f}")
    for c, x, y, rx, ry, strength in glows(e, skin) if smooth else []:
        out.append(f"{'' if x else 'one '}glow {colour(c)} soft {strength:.2f}  {at(x, y)} {rx:.1f} {ry:.1f}     # {'blush' if x else 'under the lip'}")

    # The eye that shows more of itself stands for both, where the two are on the average
    found = [t.eye(sx, q) for sx, q in zip((-1, 1), e.eyes)]
    best = found[int(found[1][:2] > found[0][:2])] if abs(found[0][0] - found[1][0]) > .05 else max(found, key=lambda q: q[1])
    p, k, (_, _, size) = best[2:5]
    centre = [(x + q["iris_x"] * s, y + q["iris_y"] * s) for _, _, q, _, (x, y, s), _ in found]
    own = next(c for c, q in zip(centre, found) if q is best)
    x, y = np.mean(centre, 0) if abs(centre[0][0] - centre[1][0]) < .15 * u else own
    place = lambda a, b: (middle + x + (a - p["iris_x"]) * size, f.y0 + y + (b - p["iris_y"]) * size)
    over = skin * np.clip(k["over"] / k["skin"], 0, 1)
    # A cooler or a much darker one is hair
    shaded = smooth and .72 * skin.sum() < over.sum() < .95 * skin.sum() and over[0] / over[2] > skin[0] / skin[2]
    out += eyes.shapes(p, k, place, over if shaded else None)
    # The light falls from one side: on the same side of both irises
    spots = [None if q[5] is None else (sx * q[5][0] * q[4][2], q[5][1] * q[4][2], q[5][2] * q[4][2], q[5][3]) for sx, q in zip((-1, 1), found)]
    if all(spots) and not alike(*spots, p["iris_w"] * size):
        spots = [next(q for q, f in zip(spots, found) if f is best)] * 2
    for i, sx in enumerate((-1, 1)):
        a, b, r, c = spots[i] or spots[1 - i] or (0, 0, 0, 0)
        if r:
            out.append(f"one ellipse {colour(c)}  {at(sx * x + a, y + b)} {r:.2f} {r:.2f}     # light")

    if all(b is None for b in t.brows):
        c, edge = hidden_brow(t, m, k["lash"], smooth)
        out.append(f"{'shape' if smooth else 'poly'} {colour(c)}  " + " ".join(at(*q) for q in edge) + "     # brow, hidden by hair")
    for i, b in enumerate(t.brows):
        if b is None or i and b is t.brows[0]:
            continue
        side = next(j for j in (0, 1) if t.found[j] is b)
        both = t.brows[0] is t.brows[1]
        out.append(f"{'' if both else 'one '}{'shape' if smooth else 'poly'} {colour(ink(f.a, e, (-1, 1)[side], b))}  "
                   + " ".join(at(dx if both else (-1, 1)[i] * dx, y) for dx, y in rim(b, u, smooth)) + "     # brow")
    if not facets and (tip := nose(t)):
        out.append(f"one shape {colour(tip[0])}  " + " ".join(at(*q) for q in tip[1]) + "     # nose")
    if e.gape:
        out += [f"{kind} {colour(c)}  " + " ".join(at(*q) for q in edge) + f"     # {what}" for kind, c, edge, what in opened(e.gape, u)]
    elif t.lips:
        n = min(map(len, t.lips))
        b, end = np.mean([q[:n] for q in t.lips], 0), np.mean([q[-1, 0] for q in t.lips])
        dx = np.linspace(0, end, n)
        # Alike on both sides, so level in the middle; thin towards the corners
        line = np.polyfit(dx ** 2, b[:, 1:3].mean(1), 1)
        thick = min(np.median(b[:, 2] - b[:, 1]), LIP * u) / 2
        dark = np.mean([ink(f.a, e, sx, q) for sx, q in zip((-1, 1), t.lips)], 0)
        deep = np.percentile(np.concatenate([q[:, 3] for q in t.lips]), 75)
        if dark.mean() > FAINT * (dark.mean() + deep):
            share = dark / (dark + deep)
            dark, thick = skin * share ** (2 * thick / (THIN * u)), THIN * u / 2
        half = [(s * end, np.polyval(line, (s * end) ** 2), thick * np.sqrt(1 - .97 * s ** 4)) for s in (0, .35, .7, .93, 1)]
        edge = lambda sign, turn: [(turn * x, y + sign * h) for x, y, h in half]
        both = edge(-1, -1)[::-1] + edge(-1, 1)[1:] + edge(1, 1)[::-1] + edge(1, -1)[1:]
        out.append(f"one shape {colour(dark)}  " + " ".join(at(*q) for q in both) + "     # mouth")
    return "\n".join(out) + "\n"


def opened(g, u):
    """An open mouth: its hollow, and the teeth and the tongue in it: (kind, colour, outline, name)."""
    rows, left, right = g["row"], even(g["left"]), even(g["right"])
    def round_it(y, a, b):
        i = np.unique(np.round(np.linspace(0, len(y) - 1, max(int(np.ptp(y) / (.05 * u)), 3))).astype(int))
        return [(a[j], y[j]) for j in i[::-1]] + [(b[j], y[j]) for j in i]
    y = rows.copy()
    y[0], y[-1] = y[0] - .5, y[-1] + .5
    out = [("one shape", g["hollow"], round_it(y, left, right), "mouth")]
    for name, most in (("teeth", .5), ("tongue", 1)):
        on = g[name]
        # What fills most of the mouth's width there, not the light at a corner
        full = np.nonzero(on.sum(1) > .3 * (right - left))[0]
        full = full[full < most * len(rows)] if name == "teeth" else full[full > .3 * len(rows)]
        if len(full) < max(.03 * u, 2):
            continue
        ends = np.array([g["x"][np.nonzero(on[i])[0][[0, -1]]] for i in full])
        y, a, b = rows[full].copy(), even(ends[:, 0] - .5), even(ends[:, 1] + .5)
        if name == "teeth":         # widest under the lip, below its dark line
            a, b = np.minimum.accumulate(a[::-1])[::-1], np.maximum.accumulate(b[::-1])[::-1]
        if name == "tongue" and full[-1] > .75 * len(rows):         # it goes down behind the lip
            y, a, b = np.append(y, rows[-1] + 2), np.append(a, a[-1]), np.append(b, b[-1])
        out.append(("in one shape", np.median(g["colours"][full][on[full]], 0), round_it(y, a, b), name))
    return out


def rim(b, u, smooth):
    """A band's outline: its upper edge outwards, the point it ends in, its lower edge back.
    Not `smooth`: only its corners."""
    dx, first, last = b[:, 0], even(b[:, 1]), even(b[:, 2])
    slope = lambda v: np.polyfit(dx[-5:], v[-5:], 1)[0]
    end = dx[-1] + np.clip((last[-1] - first[-1]) / max(slope(first) - slope(last), .8), .5, 3)
    tip = end, (first[-1] + last[-1]) / 2 + (end - dx[-1]) * (slope(first) + slope(last)) / 2
    if not smooth:
        return corners([*zip(dx, first), tip], .012 * u) + corners([tip, *zip(dx[::-1], last[::-1])], .012 * u)[1:]
    at = np.unique(np.round(np.concatenate([[0, 1], np.linspace(0, len(b) - 1, max(int(np.ptp(dx) / (.07 * u)), 4))])).astype(int))
    return [(dx[i], first[i]) for i in at] + [tip] + [(dx[i], last[i]) for i in at[::-1]]


def corners(line, off):
    """The points a line needs so that it is nowhere farther than `off` from the straight pieces."""
    p = np.array(line, float)
    way = p[-1] - p[0]
    away = np.abs((p - p[0]) @ np.array([-way[1], way[0]])) / max(np.hypot(*way), 1e-6)
    i = int(away.argmax())
    if away[i] <= off:
        return [line[0], line[-1]]
    return corners(line[:i + 1], off)[:-1] + corners(line[i:], off)
