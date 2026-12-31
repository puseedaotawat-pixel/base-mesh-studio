"""Reads a figure that is drawn with its hair and clothes on: the points of its face and body.

    python sheet.py <picture> [<side picture>]                 lists what it finds
    python sheet.py <picture> [<side picture>] --save <id>     makes characters/<id>/ of it
    ... --style <style>                                        the body to go by (else the more alike one)

Only what the picture shows is measured: the skin's colour (from the profile), eyes, brows, nose,
mouth and chin, the arms' middle line down to the fingertips, the head's dome under the hair,
the soles. The rest (shoulder, crotch, waist, knee ...) lies where the bodies that were laid
by hand have it, in shares of the eye-to-chin distance and of the arm. dressed.py works
out the body's outline under the clothes from these points.
"""
import json
import sys
from functools import lru_cache

import numpy as np

import character

SKIN = 0.2          # how unlike the skin a pixel is where something else begins
ALIKE = 0.3         # from here on two colours are simply not the same
UNEVEN = 0.11       # how much nearer to the middle one eye may begin than the other, in shares of eyes to chin
ROUGE = 0.75        # how unlike the skin its blush may be
LID = 0.05          # so high, in units, a painted lid is at least
# Shares of the distance from the eyes to the chin, alike in every body laid so far, but not in a
# chibi's: (its share, the others'). TALL: its body below the chin, and the shortest of the others
TALL = 5.2, 9
NECK, SHOULDER, ARMPIT, CHEST = (0.04, 0.075), (1.43, 1.98), (1.72, 2.54), (1.93, 2.66)
BESIDE = 0.745, 1.23        # the shoulder's joint from the middle
HAND = 0.76, 1.5
CROTCH = 0.94, 0.75         # from the shoulder down, in lengths of the whole arm
SPECK = 0.012       # a patch smaller than a square of this side, in shares of the picture's height, is no part of a figure
FLOOR = 0.88        # below this share of a figure's height a shade of the ground is a shadow
DIM = 0.55          # what is darker than this share of the ground's light is no shadow, but black shoes,
THIN = 0.012        # if it stands higher than this share of the picture
LINE = 0.02         # ground between the legs is higher than this share of the figure, a line on dark clothes is not
FLAW = 0.006        # a gap narrower than this share of the figure's height is a flaw of its mask
JAWS = 0.08         # a jaw that is wider by less than this says little about the head's size
JAW = np.arange(0.45, 0.76, 0.05)       # shares of the way from the eyes to the chin: where a style's file gives the face's width
SKIRT = 0.08        # legs that part so much lower than the style's, in shares of chin to soles, are hidden by clothes
FLAT = 0.04         # a nose whose shade is weaker than this share of the skin's light has none
HIGHEST = 1.2       # no eyes are nearer to the top of the head, in units
SHORT = 8           # a chibi: from the chin to the soles it is less than this many units (others: 8.9 and more)
LOW = 2.5           # below every chin there is a body of at least this many units
NARROW = 0.8        # a side view is narrower than this share of the front view, whose arms are held away
CRACK = 0.025       # half as wide, in units, are dark lines that the ground's colour leaves open in the hair
EARLY = 0.5         # ground this far above the expected crotch, in units, is cloth of the ground's colour
DARK = 0.1          # lashes and pupils fill at least this share of an eye
NOBODY = "หาตัวละครในรูปไม่เจอ: พื้นหลังต้องเป็นสีเรียบ"
ALONE = "เจอแค่ตัวเดียวในรูป: ต้องมีทั้งด้านหน้าและด้านข้าง เว้นช่องว่างระหว่างกัน หรือเลือกแบบแยกสองรูป"
CUT = "ตัวละครถูกขอบรูปตัด: ต้องเห็นเต็มตัวตั้งแต่หัวถึงเท้าและปลายมือ มีพื้นหลังเหลือรอบตัว"
GREY = "รูปขาวดำแยกผิวกับผมและชุดไม่ได้: ใช้รูปสี"
NO_EYES = "หาตาในภาพหน้าไม่เจอ: ภาพหน้าต้องหันตรงและเห็นตาทั้งสองข้าง"
NO_CHIN = "หาคางในภาพข้างไม่เจอ: ภาพข้างต้องเห็นหน้าหันออกด้านข้างเต็มๆ ไม่มีผมหรือผ้าบังคาง"
NO_SIDE = "หาภาพด้านข้างไม่เจอ: ต้องมีทั้งด้านหน้าและด้านข้าง (ถ้าแยกสองรูป ดูว่าใส่สลับช่องหรือไม่)"
LOWER = 0.015       # how much lower the chin is than the row where the neck's shade begins, as it is laid by hand
CHIN = 0.04         # how much lower the chin's outline ends in the side view than its light front does
HAIR = 0.08, 0.2    # thickness of the hair on the head, least and most
HIGHER = 0.15       # how much higher than the base's a skull may be
# An ear's top, outermost point and lobe: from the head's side, below the eyes, behind the nose's tip
# (a smooth base's round ears are its own)
EARS = {"round": ((0.10, -0.17, 1.28), (0.20, 0.11, 1.45), (-0.03, 0.45, 1.145)),
        "long": ((0.0, -0.28, 1.15), (0.85, -0.47, 2.16), (-0.11, 0.36, 1.13))}
ARCH = 0.1          # how high a brow is bent, in shares of its length, where only a glimpse of it is seen
OFF = 0.2           # a hand seen end-on so far, in units, from where the style's arm would be tells better where the arm is
NARROWER = 0.85     # so much nearer than expected a shoulder must be for the trunk to tell where it is
OUTSIDE = 1.08      # the shoulder's joint against the trunk's half width right under a level arm
LONG = 0.35         # an ear that stands farther out from the head is a long one,
HUMAN = 0.08        # people's faces differ from the base's of a style of real proportions ("human" in its file) by no more than about this
REDDER = 1.25       # the inside of an open mouth is so much redder than the skin
GAPES = 0.14, 0.25, 0.2     # its least height and width, in units, and the share of it that is hollow
BLUNT = 0.38        # unless it is higher than this a little inside of its end: a round one that sticks out


class Unread(Exception):
    """The picture does not show what is needed; the text is for the user."""


class Bodiless(Unread):
    """The wanted style has no body to put under hair and clothes."""


# ------------------------------------------------------------------ the figures

@lru_cache(32)
def weights(n, s):
    """The matrix that blurs a line of n pixels; its ends go on as they are."""
    r = int(np.ceil(3 * s))
    k, m = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2), np.zeros((n, n))
    np.add.at(m, (np.repeat(np.arange(n), 2 * r + 1), np.clip(np.add.outer(np.arange(n), np.arange(-r, r + 1)), 0, n - 1).ravel()), np.tile(k / k.sum(), n))
    return m


def blur(v, s, axis):
    r = int(np.ceil(3 * s))
    v = np.moveaxis(np.asarray(v, float), axis, 0)
    if r > 6 and len(v) < 60 * r:           # so wide that the matrix is quicker
        return np.moveaxis(np.tensordot(weights(len(v), float(s)), v, 1), 0, axis)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    p = np.concatenate([np.repeat(v[:1], r, 0), v, np.repeat(v[-1:], r, 0)])
    return np.moveaxis(sum(w * p[i:i + len(v)] for i, w in enumerate(k / k.sum())), 0, axis)


def soft(a, s):
    return blur(blur(a, s, 0), s, 1)


def ground(a):
    """What is behind the figures: a smooth surface through the pixels that are plainly no
    figure, and how noisy they are."""
    h, w = a.shape[:2]
    y, x = np.mgrid[0:h:4, 0:w:4]
    s = a[::4, ::4].astype(float)
    edge = np.median(np.concatenate([s[0], s[:, 0], s[:, -1]]), 0)
    t = np.stack([(x / w * 2 - 1) ** i * (y / h * 2 - 1) ** j for i in range(4) for j in range(4 - i)], -1)
    use = np.abs(s - edge).max(-1) < 30
    for limit in (12, 8, 6):
        c = np.linalg.lstsq(t[use], s[use], rcond=None)[0]
        off = np.abs(s - t @ c).max(-1)
        noise = np.median(off[use])
        use = off < max(limit, 4 * noise)
    return np.repeat(np.repeat(t @ c, 4, 0)[:h], 4, 1)[:, :w], noise


def solid(a):
    """Pixels that are no background, and those of them that may be a shadow on it."""
    a = a.astype(float)
    b, noise = ground(a)
    limit = max(14, 5 * noise)
    on = np.abs(a - b).max(-1) > limit
    s = (a * b).sum(-1) / (b * b).sum(-1)
    shade = on & (s < 1) & (np.abs(a - s[..., None] * b).max(-1) < limit)
    return on, shade & ~high(shade & (s < DIM), round(THIN * len(a)))


def high(on, k):
    """What of a mask stands at least k rows high."""
    h = len(on)
    if k < 2 or k > h:
        return on & (k < 2)
    total = lambda m: np.concatenate([np.zeros_like(m[:1], int), np.cumsum(m, 0, dtype=int)])
    s, y = total(on), np.arange(h)
    starts = total(np.concatenate([s[k:] - s[:-k] == k, np.zeros_like(on[:k - 1])]))
    return starts[y + 1] > starts[np.maximum(y - k + 1, 0)]


def runs(line, gap=0):
    """[start, end) of the stretches that are on; those that are less than `gap` apart are one."""
    d, out = np.diff(np.concatenate([[0], np.asarray(line, int), [0]])), []
    for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
        if out and a - out[-1][1] < gap:
            a = out.pop()[0]
        out.append((a, b))
    return out


def patches(on):
    """The connected spots of a mask, numbered from 1."""
    out, parent, before = np.zeros(on.shape, int), [0], []

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for y, line in enumerate(on):
        now = []
        for a, b in runs(line):
            hit = {root(n) for c, d, n in before if c < b and d > a}
            n = min(hit) if hit else len(parent)
            if not hit:
                parent.append(n)
            for q in hit:
                parent[q] = n
            now.append((a, b, n))
            out[y, a:b] = n
        before = now
    return np.array([root(i) for i in range(len(parent))])[out]


class Figure:
    """One view: its box in the picture, which pixels it covers, and their colours."""
    def __init__(self, a, on, shade, x0, x1):
        plain = on[:, x0:x1].copy()
        rows = np.nonzero(plain.sum(1) > 1)[0]
        floor = int(rows[0] + FLOOR * (rows[-1] - rows[0]))         # higher up a shade is black hair or grey cloth
        plain[floor:] &= ~shade[floor:, x0:x1]
        rows = np.nonzero(plain.sum(1) > 1)[0]
        self.x0, self.x1, self.y0, self.y1 = int(x0), int(x1), int(rows[0]), int(rows[-1]) + 1
        self.tall = self.own = self.y1 - self.y0        # own: before it is made taller
        self.on = plain[self.y0:self.y1]
        self.a = a[self.y0:self.y1, x0:x1].astype(float)
        self.flipped = False

    def taller(self, a, tall):
        """Reaches up to `tall` rows above the soles, so that two figures on one floor have the same rows."""
        more = tall - self.tall
        above = a[max(self.y0 - more, 0):self.y0, self.x0:self.x1].astype(float)
        above = np.concatenate([np.repeat((above if len(above) else self.a)[:1], more - len(above), 0), above])
        self.a, self.on = np.concatenate([above, self.a]), np.concatenate([np.zeros((more, self.on.shape[1]), bool), self.on])
        self.y0, self.tall = self.y0 - more, tall

    def extent(self, y):
        x = np.nonzero(self.on[int(np.clip(y, 0, self.tall - 1))])[0]
        return (int(x[0]), int(x[-1]) + 1) if len(x) else None

    def flip(self):
        self.on, self.a, self.flipped = self.on[:, ::-1], self.a[:, ::-1], not self.flipped

    def column(self, x):
        """A column of the figure -> of the picture."""
        return self.x1 - x if self.flipped else self.x0 + x


def figures(a):
    """The figures of a picture, left to right."""
    on, shade = solid(a)
    number = patches(on)
    on &= np.bincount(number.ravel())[number] > (SPECK * len(a)) ** 2       # compression leaves dots round a figure
    # A shadow lies on the floor; higher up it is cloth
    rows = np.nonzero(on.any(1))[0]
    plain, found = on & ~shade, []
    if len(rows):
        floor = int(rows[0] + FLOOR * (rows[-1] - rows[0]))
        plain[:floor] = on[:floor]
    for x0, x1 in runs(plain.sum(0) > 1):
        rows = np.nonzero(plain[:, x0:x1].sum(1) > 1)[0]
        if len(rows) and rows[-1] - rows[0] > 0.4 * len(a):
            found += apart(a, on, shade, number, x0, x1) or [Figure(a, on, shade, x0, x1)]
    return sorted(found, key=lambda f: f.x0 + f.x1)


def apart(a, on, shade, number, x0, x1):
    """Views that share columns, because hair or a hand of one reaches past the edge of the next, with
    ground between them: one figure each. None where there is only one."""
    here = np.where(on, number, 0)[:, x0:x1]
    boxes = {}
    for n in np.unique(here[here > 0]):
        y, x = np.nonzero(here == n)
        boxes[n] = x0 + x.min(), x0 + x.max() + 1, np.ptp(y)
    tall = [n for n, q in boxes.items() if q[2] > .7 * max(q[2] for q in boxes.values()) and q[1] - q[0] > .1 * q[2]]
    if len(tall) < 2:
        return None
    # A loose piece goes with the view it lies in, or next to
    away = lambda p, q: (max(q[0] - p[0], p[1] - q[1], 0), abs(sum(q[:2]) - sum(p[:2])))
    owner = {n: n if n in tall else min(tall, key=lambda t: away(q, boxes[t])) for n, q in boxes.items()}
    behind, out = ground(a)[0], []
    for t in tall:
        own = [n for n in boxes if owner[n] == t]
        mask = np.isin(number, own)
        alone = np.where((on & ~mask)[..., None], behind, a)
        out.append(Figure(alone, mask, shade, min(boxes[n][0] for n in own), max(boxes[n][1] for n in own)))
    return out


# ------------------------------------------------------------------ colours

def feature(c):
    """Colours as places, so that one colour in light and in shade lies close together."""
    c = np.asarray(c, float) + 4
    return np.concatenate([np.log(c[..., :1] / c[..., 1:2]) * 2.2, np.log(c[..., 2:] / c[..., 1:2]) * 1.6,
                           np.log(c.mean(-1, keepdims=True) / 128) * 0.55], -1)


def palette(c, n=8):
    """A few typical colours of a sample, from its darkest to its lightest."""
    c = np.asarray(c, float).reshape(-1, 3)
    return np.array([np.median(q, 0) for q in np.array_split(c[np.argsort(c.sum(1))], n) if len(q)])


def unspilled(a, on):
    """The picture without the light that a studio's green (or blue) ground throws on the figure."""
    a = a.astype(float)
    if on.all():
        return a
    ground = np.median(a[~on], 0)
    k = int(ground.argmax())
    rest = [i for i in range(3) if i != k]
    if ground[k] - ground[rest].max() < 90:
        return a
    a[..., k] = np.where(on, np.minimum(a[..., k], a[..., rest].max(-1)), a[..., k])
    return a


def unlike(c, colours):
    """How far each colour is from the nearest one of a palette."""
    f, out = feature(c), np.inf
    for q in feature(colours):
        out = np.minimum(out, ((f - q) ** 2).sum(-1))
    return np.sqrt(out)


# ------------------------------------------------------------------ the head

def opened(on, r):
    """The mask without what a disc of radius r does not fit into: spikes, tails, horns."""
    r = max(int(round(r)), 1)
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    disc, pad = (x * x + y * y <= r * r).astype(float), np.pad(on, r).astype(float)
    size = [n + 2 * r for n in pad.shape]
    k = np.fft.rfft2(disc, size)
    spread = lambda m: np.fft.irfft2(np.fft.rfft2(m, size) * k, size)[r:-r, r:-r]
    fits = spread(pad) > disc.sum() - .5
    return (spread(fits.astype(float)) > .5)[r:-r, r:-r]


def closed(on, r):
    """The mask with its cracks and small holes filled."""
    p = 2 * max(int(round(r)), 1)
    return ~opened(~np.pad(on, p), r)[p:-p, p:-p]


def chins(s):
    """Rows of the side view (looking right) where the outline falls back as it does under a chin."""
    edge, rows = front_edge(s), np.arange(int(.09 * s.tall), int(.6 * s.tall))
    drop = np.array([edge[y - 2:y + 1].min() - edge[y + 1:y + 5].max() for y in rows])
    peak = [i for i in range(len(rows)) if drop[i] > .004 * s.tall and drop[i] >= drop[max(i - 6, 0):i + 7].max()]
    found = [int(rows[i]) + 1 for i in sorted(peak, key=lambda i: -drop[i])[:4]]
    return [y for y in found if edge[y - 3:y].min() - np.median(edge[y:y + 5]) >= .008 * s.tall]


def front_edge(s):
    return np.array([(s.extent(y) or (0, 0))[1] for y in range(s.tall)], float)


class Profile:
    """The side view (looking right) with its chin in a row: the face's front edge, the nose, the skin."""
    def __init__(self, s, chin):
        tall, edge = s.tall, front_edge(s)
        self.edge, self.chin = edge, chin
        r, size = int(.02 * tall), tall * max(1, chin / tall / .25)      # the face of a large head is longer
        stands = lambda y: min(edge[y] - edge[max(y - r, 0):y].min(), edge[y] - edge[y + 1:y + r].min(), .02 * tall)
        rows = np.arange(max(int(chin - .08 * size), 1), int(chin - .022 * size))
        out = np.array([stands(y) + .01 * edge[y] for y in rows])
        self.nose = int(np.median(rows[out > out.max() - .3]))
        self.unit = (chin - self.nose) / .645          # eyes to chin, about
        c = np.concatenate([s.a[y, max(int(edge[y] - .3 * self.unit), 0):int(edge[y] - 3)]
                            for y in range(int(self.nose - .1 * self.unit), chin - 2)])
        self.skin, self.mixed = palette(c), float(np.median(unlike(c, np.median(c, 0)[None])))


def cheeks(off, nose, unit):
    """The middle of the lower face, where its skin reaches as far on both sides, or None."""
    found = []
    for line in off[int(nose + .1 * unit):int(nose + .7 * unit)]:
        wide = [(b - a, (a + b) / 2) for a, b in runs(line < SKIN) if b - a > .5 * unit and abs((a + b - len(line)) / 2) < (b - a) / 2 + .2 * unit]
        if wide:
            found.append(max(wide)[1])
    return np.median(found) if len(found) > .2 * unit else None


def pair(a, off, nose, unit, high=None):
    """The eyes: two spots unlike skin, equally far from the middle, equally high and of the same colours,
    with skin between and under them: (how clear they are, the middle, how far from it, the row).
    `off`: how unlike skin every pixel is. `high`: they lie below this row."""
    y0, w = max(int(nose - 1.1 * unit), 0), off.shape[1]
    u, best = np.clip(off[y0:int(nose + .9 * unit)], 0, .6) / .6, None
    c = soft(feature(a[y0:int(nose + .9 * unit)]), 1)
    rows = np.arange(int(max(nose - .75 * unit, high or 0)) - y0, int(nose - .12 * unit) - y0)
    if len(rows) < 2:
        return -1.0, w / 2, .42 * unit, int(nose - .4 * unit)
    low = np.minimum(rows + int(.33 * unit), len(u) - 1)
    d, dx = np.arange(.28 * unit, .6 * unit, 1), np.arange(int(.8 * unit))
    e = [soft(u, s) for s in (.085 * unit, .055 * unit)]
    zeros, middle = np.arange(w / 2 - .35 * unit, w / 2 + .35 * unit, 1), cheeks(off, nose, unit)
    if middle is not None and (near := np.abs(zeros - middle) < .15 * unit).any():
        zeros = zeros[near]         # else a strand of hair between the eyes may stand for one of them
    for zero in zeros:
        at = lambda q: np.clip(np.round(zero + q).astype(int), 0, w - 1)
        l, r, m = at(-d), at(d), int(round(zero))
        # A strand of hair beside the nose may stand where an eye would, but not look like the other one
        differ = np.sqrt(((c[:, at(-dx)] - c[:, at(dx)]) ** 2).sum(-1))
        differ = soft(np.minimum(differ, ALIKE) / ALIKE, .08 * unit)[np.ix_(rows, np.round(d).astype(int))]
        for q in e:
            v = (np.minimum(q[np.ix_(rows, l)], q[np.ix_(rows, r)]) - .5 * q[rows, m][:, None]
                 - .25 * (q[np.ix_(low, l)] + q[np.ix_(low, r)]) - .1 * ((d / unit - .42) / .1) ** 2)
            i, j = np.unravel_index((v - .5 * differ).argmax(), v.shape)
            if best is None or v[i, j] - .5 * differ[i, j] > best[0]:
                best = v[i, j] - .5 * differ[i, j], v[i, j], zero, d[j], int(rows[i]) + y0
    return best[1:]


class Face:
    """The face in the front view: rows of the figure, distances from the middle. `chin`: how high
    above the soles it is in the side view. `gapes`: whether to look for an open mouth."""
    def __init__(self, f, s, chin, gapes=True):
        self.gapes = gapes
        self.f, p = f, Profile(s, s.tall - chin)
        self.profile, self.skin, self.s_tall, k = p, p.skin, s.tall, f.tall / s.tall
        nose, unit = p.nose * k, p.unit * k
        if not len(p.skin):
            raise Unread(NO_CHIN)
        self.off = unlike(f.a[:int(max(f.tall * .42, nose + 2 * unit))], p.skin)          # how unlike skin every pixel is
        self.light = f.a[:len(self.off)].mean(2)
        # An eye's white, and the light in it, is paler than skin
        pale, m = lambda c: 1 - c.min(-1) / np.maximum(c.max(-1), 1), np.median(p.skin, 0)
        c = f.a[:len(self.off)]
        self.white = (pale(c) < .6 * pale(m)) & (self.light > .75 * m.mean())
        self.dark = self.light < .5 * m.mean()          # as dark as this no skin is
        # Skin under rouge is redder and as light
        self.rouge = (self.off >= SKIN) & (self.off < ROUGE) & ~self.white & (c[..., 0] > .85 * m[0]) & (c[..., 0] > c[..., 1]) & (c[..., 1] > .9 * c[..., 2])
        self.lids = (self.off >= SKIN) & ~self.dark & ~self.white & (c[..., 0] > 1.25 * c[..., 1:].max(-1))
        high = None
        while True:         # hair on both temples may be the clearest pair: then the eyes are farther down
            clear, zero, d, row = pair(f.a, self.off, nose, unit, high)
            if clear < .05:
                raise Unread(NO_EYES)
            try:
                return self.look(zero, d, row, unit)
            except Unread:
                high = row + .12 * unit

    def look(self, zero, d, row, unit):
        """Measures the face whose eyes are about there: `d` from the middle, in this row."""
        p, k = self.profile, self.f.tall / self.s_tall
        self.zero = self.middle(zero, row, unit)
        m = int(round(self.zero))
        down = self.light[:, m - 2:m + 3].mean(1)
        # The chin ends where the neck's shade begins
        rows = np.arange(int(p.chin * k - .12 * unit), int(p.chin * k + .06 * unit))
        self.chin = int(rows[np.argmax([down[y - 2:y].mean() - down[y:y + 2].mean() for y in rows])])
        # The shade under the nose ends where the light comes back; the mouth is the darkest line below it
        gape = self.gape = self.opened_mouth(row, unit) if self.gapes else None
        rows = np.arange(*(int(row + t * (self.chin - row)) for t in (.4, .58)))
        if gape:
            rows = np.arange(int(row + .2 * unit), int(gape["row"][0] - .05 * unit))
        y = self.nose = int(rows[np.argmax([down[y:y + 2].mean() - down[y - 2:y].mean() for y in rows])])
        dark, lit = down[y - 3:y + 1].min(), down[y + 1:y + 5].max()
        while down[self.nose] < dark + .8 * (lit - dark):
            self.nose += 1
        self.flat = lit - dark < FLAT * np.median(p.skin, 0).mean()
        r, rows = max(2, round(.05 * unit)), np.arange(int(self.nose + .06 * unit), int(self.chin - .2 * unit))
        self.mouth = .5 + int(rows[np.argmax([min(down[y - r], down[y + r]) - down[y] for y in rows])])
        if gape:
            self.mouth = float(gape["row"][[0, -1]].mean())
        blurred = soft(np.clip(self.off, 0, .8), .04 * unit)
        self.eyes = [self.eye(sx, d, row, unit, blurred) for sx in (-1, 1)]
        self.alike(*self.eyes, unit)
        self.iris = np.mean([(e["top"] + e["bottom"]) / 2 for e in self.eyes]) + .02 * unit
        self.unit = (self.chin - self.iris) * (1 + LOWER)
        dark = [self.dark[int(e["top"]):int(e["bottom"]) + 1, slice(*sorted((self.at(sx, e["inner"]), self.at(sx, e["outer"]) + 1)))].mean()
                for sx, e in zip((-1, 1), self.eyes)]
        if self.iris < HIGHEST * self.unit or np.mean(dark) < DARK:         # those were strands of hair
            raise Unread(NO_EYES)
        self.brows = [self.brow(sx, e) for sx, e in zip((-1, 1), self.eyes)]
        self.glimpse = None if any(map(len, self.brows)) else self.glimpsed()
        self.corner = np.mean([self.lip(sx) for sx in (-1, 1)]) if not gape else (gape["right"] - gape["left"]).max() / 2

    def opened_mouth(self, row, unit):
        """A mouth that stands open, by rows from its upper edge down: {row, left, right: from the middle,
        inside: what is teeth or tongue there}; or None. The hollow of it is a dark red, as no closed mouth, shade or
        beard is."""
        y0, y1, m = int(row + .3 * unit), int(self.chin - .04 * unit), int(round(self.zero))
        x0, x1 = max(m - int(.65 * unit), 0), m + int(.65 * unit)
        c, light = self.f.a[y0:y1, x0:x1].astype(float), self.light[y0:y1, x0:x1]
        plain, ratio = np.median(self.skin, 0), c[..., 0] / np.maximum(c[..., 1], 1)
        red = ratio > REDDER * plain[0] / plain[1]
        hollow = red & (light < .5 * plain.mean())
        numbers = patches(red | self.white[y0:y1, x0:x1])
        for n in np.unique(numbers[:, max(m - x0 - 1, 0):m - x0 + 2]):
            part = numbers == n
            rows, columns = np.nonzero(part.any(1))[0], np.nonzero(part.any(0))[0]
            if not n or np.ptp(rows) + 1 < GAPES[0] * unit or np.ptp(columns) + 1 < GAPES[1] * unit or hollow[part].mean() < GAPES[2]:
                continue
            ends = np.array([np.nonzero(part[y])[0][[0, -1]] for y in rows])
            return {"row": y0 + rows + .5, "left": x0 + ends[:, 0] - self.zero, "right": x0 + ends[:, 1] + 1 - self.zero,
                    "hollow": np.median(c[part & hollow], 0),
                    "teeth": (part & self.white[y0:y1, x0:x1])[rows], "tongue": (part & red & ~hollow)[rows],
                    "x": x0 + np.arange(x1 - x0) + .5 - self.zero, "colours": c[rows]}
        return None

    def at(self, sx, dx):
        return int(np.clip(np.floor(self.zero + sx * dx), 0, self.off.shape[1] - 1))

    def shades(self):
        """The skin's colours, and what they turn into in the shade: towards the neck's under the chin."""
        u = self.unit
        c = self.f.a[int(self.chin + .05 * u):int(self.chin + .15 * u), self.at(-1, .12 * u):self.at(1, .12 * u)].reshape(-1, 3)
        shade, skin = np.median(c, 0), np.median(self.skin, 0)
        if not (shade[0] > shade[1] > shade[2] and shade.mean() < skin.mean()):         # a collar
            return self.skin
        return np.concatenate([self.skin, [skin + t * (shade - skin) for t in (.35, .6, .8, 1)]])

    def middle(self, zero, row, unit):
        """The column about which the face is most alike on both sides. What differs counts the same
        however much it does: a strand of hair on one side is not to pull the middle towards it."""
        y0, y1 = int(row - .5 * unit), int(row + 1.1 * unit)
        c = soft(feature(self.f.a[y0:y1]), 1)[int(.2 * unit):int(1.5 * unit)]
        dx, x = np.arange(1, .62 * unit, 1), np.arange(c.shape[1])
        def side(z, sx):
            at = z + sx * dx - .5
            i = np.clip(np.floor(at).astype(int), 0, len(x) - 2)
            return c[:, i] + (at - i)[:, None] * (c[:, i + 1] - c[:, i])
        off = lambda z: np.sqrt(((side(z, -1) - side(z, 1)) ** 2).sum(-1))
        return min(np.arange(zero - .16 * unit, zero + .16 * unit, .25), key=lambda z: np.minimum(off(z), ALIKE).mean())

    def eye(self, sx, d, row, unit, blurred):
        """How far an eye reaches: from the middle, and up and down at its iris. `limit`: how far the
        skin below it reaches, so that hair beside the eye does not count."""
        off = lambda y, dx: self.off[int(y), self.at(sx, dx)]
        _, d, row = max((blurred[y, self.at(sx, dx)], dx, y) for y in range(int(row - .12 * unit), int(row + .12 * unit))
                        for dx in np.arange(d - .14 * unit, d + .1 * unit, 1))
        level, dim = min(SKIN + .1, .6 * off(row, d)), np.median(self.skin, 0).mean()
        on, rim = (self.filled((self.off > v) | self.white | self.dark, sx, row, unit) for v in (level, level - .05))
        def end(dx, way, most):
            y = row
            while abs(y - row) < most * unit and on(y + way, dx):
                y += way
            return y
        def lower_end(dx):
            """An iris may be as light as skin at its foot: the rim under it still belongs to the eye."""
            y = end(dx, 1, .5)
            rest = [on(q, dx) for q in range(y + 1, int(y + .16 * unit))]
            if True in rest and (self.light[y + 1:y + 1 + rest.index(True), self.at(sx, dx)] < .85 * dim).all():
                y += rest.index(True) + 1
                while y - row < .5 * unit and on(y + 1, dx):
                    y += 1
            return y
        def upper_end(dx, most):
            """Painted lids and the fold above them are unlike skin too: the eye ends at the lashes under them."""
            top, x, lash = end(dx, -1, most), self.at(sx, dx), None
            for y in range(int(row), int(top) - 1, -1):
                if self.dark[y, x]:
                    lash = y if lash is None or lash - y == 1 else lash
                elif lash is not None and lash - y > LID * unit and self.lids[y:lash, x].all():
                    return lash
            return top
        inner, outer = [], []
        under = max(row + .3 * unit, np.median([end(d + q, 1, .5) for q in range(-2, 3)]) + .06 * unit)
        for lower in np.arange(0, .3, .06) * unit:          # an eye that stands lower ends farther down
            far = []
            for y in range(int(under + lower), int(under + lower + .12 * unit)):
                dx = d
                while dx < .95 * unit and (off(y, dx + 1) < SKIN or self.rouge[y, self.at(sx, dx + 1)]):
                    dx += 1
                far.append(dx)
            limit = np.median(far) + .03 * unit
            if limit > d + .15 * unit:
                break
        for y in range(int(row - .12 * unit), int(row + .12 * unit)):
            dx = d
            while dx > .1 * unit and on(y, dx - 1):
                dx -= 1
            inner.append(dx)
        for y in range(int(row - .26 * unit), int(row + .12 * unit)):
            dx = d
            while dx < limit and rim(y, dx + 1):
                dx += 1
            if on(y, d):
                outer.append(dx)
        e = {"inner": np.percentile(inner, 20), "outer": np.percentile(outer or [d], 85) + 1, "limit": limit, "level": level}
        e["iris"] = d
        for _ in range(2):          # its height at the iris, and the iris from that
            columns = [dx for dx in np.arange(e["iris"] - .08 * unit, e["iris"] + .08 * unit, 1) if on(row, dx)] or [d]
            # A large eye ends farther up; but where nothing ends there, hair hangs over it
            top, higher = ([upper_end(dx, most) for dx in columns] for most in (.34, .62))
            if np.mean([row - y < .6 * unit for y in higher]) > .5:
                top = higher
            e["top"], e["bottom"] = np.median(top), np.median([lower_end(dx) + 1 for dx in columns])
            # The iris: what is neither skin nor white, below the lashes
            dx = np.arange(e["inner"], e["outer"], 1)
            rows = range(int(e["top"] + .3 * (e["bottom"] - e["top"])), int(e["bottom"]))
            c = np.array([[self.f.a[y, self.at(sx, q)] for q in dx] for y in rows])
            white = ((c.max(-1) - c.min(-1)) / np.maximum(c.max(-1), 1) < .14) & (c.mean(-1) > .72 * self.skin[4].mean())
            dark = (np.array([[off(y, q) for q in dx] for y in rows]) > level) & ~white
            e["iris"] = (dark.sum(0) * (dx + .5)).sum() / max(dark.sum(), 1)
        return e

    def alike(self, a, b, unit):
        """Hair or a brow that touches one eye makes it reach farther up or in than the other one."""
        up, down = a["top"] - b["top"], a["bottom"] - b["bottom"]
        tilt = np.sign(up) * min(abs(up), abs(down)) if up * down > 0 else 0        # one may stand a little higher
        a["top"] = b["top"] = max(a["top"] - tilt / 2, b["top"] + tilt / 2)
        a["bottom"] = b["bottom"] = min(a["bottom"] - tilt / 2, b["bottom"] + tilt / 2)
        if abs(a["inner"] - b["inner"]) > UNEVEN * unit:
            a["inner"] = b["inner"] = max(a["inner"], b["inner"])

    def filled(self, on, sx, row, unit):
        """A mask around an eye without the blush under it, its small holes closed, by row and distance from the middle."""
        y0, x0 = int(row - .7 * unit), int(np.floor(self.zero)) - int(1.1 * unit) * (sx < 0)
        window = slice(max(y0, 0), int(row + .6 * unit)), slice(max(x0, 0), x0 + int(1.1 * unit))
        part, blush = on[window].copy(), patches(self.rouge[window])
        for n in range(1, blush.max() + 1):
            if (patch := blush == n).sum() > .06 * unit ** 2:
                part[patch] = False
        holes = patches(~part)
        edge = {*holes[0], *holes[-1], *holes[:, 0], *holes[:, -1]}
        for n in range(1, holes.max() + 1):
            if n not in edge and (hole := holes == n).sum() < .012 * unit ** 2:         # a larger one is the lid under hair
                part[hole] = True
        def at(y, dx):
            y, x = int(y) - max(y0, 0), self.at(sx, dx) - max(x0, 0)
            return bool(0 <= y < part.shape[0] and 0 <= x < part.shape[1] and part[y, x])
        return at

    def brow(self, sx, e):
        """The brow on one side: (from the middle, first row, last row) of the columns where skin
        shows above and below it."""
        unit, chains = self.unit, []
        stop = e["top"] - max(.42 * unit, .9 * (e["bottom"] - e["top"]))
        for dx in np.arange(.08 * unit, min(e["outer"] + .12 * unit, e["limit"] + .05 * unit), 1):
            c, y = self.off[:, self.at(sx, dx)], int(e["top"] + .1 * unit)
            while y > stop and c[y] > SKIN:             # out of the eye
                y -= 1
            lash, y = y, y - 1
            for _ in range(2):
                while y > stop and c[y] <= SKIN:        # over the lid
                    y -= 1
                low = y + 1
                while y > stop - .2 * unit and c[y] > SKIN:
                    y -= 1
                if lash - low > .15 * unit or low - y > .06 * unit:
                    break                               # else it is the lid's fold
            else:
                continue
            if low - 1 <= stop or c[y] > SKIN or not 0 < low - 1 - y < .2 * unit:
                continue
            now = dx, y + 1, low
            near = [q for q in chains if dx - q[-1][0] < .16 * unit and abs(q[-1][1] - now[1]) + abs(q[-1][2] - now[2]) < .02 * unit * (dx - q[-1][0]) + .06 * unit]
            if near:
                max(near, key=len).append(now)
            else:
                chains.append([now])
        return np.array(max(chains, key=len)) if chains and max(map(len, chains)) > .1 * unit else np.zeros((0, 3))

    def glimpsed(self):
        """A piece of a brow that shows between strands of hair, a dark line with skin right above and
        below it: (from the middle, row), or None."""
        u, groups = self.unit, []
        r = max(2, round(.08 * u))
        for sx, e in zip((-1, 1), self.eyes):
            for dx in np.arange(.1 * u, e["outer"] + .1 * u, 1):
                light, skin = self.light[:, self.at(sx, dx)], self.off[:, self.at(sx, dx)] < SKIN
                for y in range(int(e["top"] - .42 * u), int(e["top"] - .12 * u)):
                    above, below = (np.where(skin[q], light[q], 0).max() for q in (slice(y - r, y), slice(y + 1, y + r + 1)))
                    if light[y] > min(light[y - 1], light[y + 1], .8 * above, .8 * below):
                        continue
                    near = [g for g in groups if g[-1][0] == sx and 0 < dx - g[-1][1] < 2.5 and abs(y - g[-1][2]) < 2]
                    if near:
                        near[0].append((sx, dx, y))
                    else:
                        groups.append([(sx, dx, y)])
        best = max(groups, key=len, default=[])
        return tuple(np.mean(best, 0)[1:] + .5) if len(best) > 1 else None

    def lip(self, sx):
        """How far the mouth reaches."""
        y, r = int(self.mouth), max(2, round(.05 * self.unit))
        dark = lambda dx: min(self.light[y - r - 1, self.at(sx, dx)], self.light[y + r + 1, self.at(sx, dx)]) - self.light[y - 1:y + 2, self.at(sx, dx)].min()
        least, dx = .4 * np.median([dark(q) for q in range(4)]), 2.0
        while dx < .4 * self.unit and max(dark(dx), dark(dx + 1)) > least:
            dx += 1
        return dx


# ------------------------------------------------------------------ the arms

def held_out(f, zero, shoulder):
    """Whether the arms are held out to the sides: their tips are farther out than down from the shoulder."""
    x, slopes = np.arange(f.on.shape[1]) + .5 - zero, []
    for sx in (-1, 1):
        far = np.where(f.on, x * sx, 0).max(1)[int(shoulder[1] - .5 * shoulder[0]):]
        slopes.append((far.argmax() - .5 * shoulder[0]) / max(far.max() - shoulder[0], 1))
    return max(slopes) < 1


def arm_line(f, zero, sx, low):
    """One arm of the front view from the top down: (row, inner edge, outer edge), from the middle."""
    x, out, last = (np.arange(f.on.shape[1]) + .5 - zero) * sx, [], None
    for y in range(int(low), f.tall):
        r = [(max(x[a], x[b - 1]) + .5, min(x[a], x[b - 1]) - .5) for a, b in runs(f.on[y], FLAW * f.tall) if b - a > 1]
        r = [q for q in r if q[0] > 0]
        if not r or last and (max(r)[0] < last[1] or last[0] - max(r)[0] > .03 * f.tall):
            break                               # below the hand: a leg, or nothing
        last = max(r)
        out.append((y, last[1], last[0]))
    return np.array(out)


def level_line(f, zero, sx, chin, unit):
    """An arm that is held out, from its tip inwards up to the body: (from the middle, upper edge, lower edge)."""
    x, out, last = (np.arange(f.on.shape[1]) + .5 - zero) * sx, [], None
    y0, y1 = int(chin - .5 * unit), int(chin + 5 * unit)
    for i in np.argsort(-x):
        if x[i] < .8 * unit:
            break
        r = [(a + y0, b + y0) for a, b in runs(f.on[y0:y1, i], FLAW * f.tall) if b - a > 1]
        if last:
            r = [q for q in r if q[0] < last[1] and q[1] > last[0]]
        if not r:
            if len(out) > .5 * unit:
                break
            out, last = [], None                # something loose out there
            continue
        last = max(r, key=lambda q: q[1] - q[0])
        out.append((x[i], *last))
    out = np.array(out).reshape(-1, 3)
    # At the body it is as thick as the chest
    thick = out[:, 2] - out[:, 1]
    body = np.nonzero((thick > 2 * np.median(thick)) & (out[:, 0] < 2.5 * unit))[0]
    return out[:body[0]] if len(body) else out


def arm_joints(lines, unit, about, hand, flat=False):
    """Shoulder, elbow, wrist and fingertip, the mean of both arms: two equal bones and a hand
    through the middle of the outline. `about`: where the shoulder should be. `flat`: the arms are held
    out, and lines go by columns: how far out the shoulder is is taken from `about`, else its row is."""
    points, tips = [], []
    for l in lines:
        if flat:
            free = l[::-1]                      # from the body to the tip, as the other one
        else:
            free = l[l[:, 1] > 0]               # where the arm is clear of the body
        if len(free) < hand:
            raise Unread("แขนแนบลำตัวหรือไม่เห็นเต็มแขน: ต้องกางแขนให้เห็นช่องระหว่างแขนกับตัว (A-pose หรือ T-pose)")
        points.append(np.stack([free[:, 1:].mean(1), free[:, 0] + .5 * (not flat), free[:, 2] - free[:, 1]], 1))
        tips.append((free[free[:, 0] > free[-1, 0] - .08 * unit, 1:].mean(), free[-1, 0] + (.5 if flat else 1)))
    # Below: along the arm is the second number, across it the first
    if flat:
        about = about[::-1]
    p, tip = np.concatenate(points), np.mean(tips, 0)
    away = np.hypot(p[:, 0] - tip[0], p[:, 1] - tip[1])
    wrist = np.median(p[np.abs(away - hand) < .1 * hand, :2], 0)
    wrist = tip + (wrist - tip) * hand / np.hypot(*(wrist - tip))
    q = p[p[:, 1] < wrist[1]]
    weight = 1 / np.maximum(q[:, 2], 1) ** 1.5          # wide sleeves hang off the middle
    weight, best = weight / weight.sum(), None
    reach = (-.7, .7) if flat else (-.43, .67)
    for x in np.arange(about[0] + reach[0] * unit, about[0] + reach[1] * unit, 1):
        s = np.array([x, about[1]])
        way = wrist - s
        for bend in np.arange(-.12, .121, .01):
            e = s + way / 2 + np.array([way[1], -way[0]]) * bend
            on = np.where(q[:, 1] < e[1], s[0] + (q[:, 1] - s[1]) * (e[0] - s[0]) / (e[1] - s[1]),
                          e[0] + (q[:, 1] - e[1]) * (wrist[0] - e[0]) / (wrist[1] - e[1]))
            cost = ((weight * np.hypot((q[:, 0] - on) / unit, .05)).sum() + .03 * ((x - about[0]) / unit / (.4 if flat else .12)) ** 2
                    + .03 * (bend / .05) ** 2)
            if best is None or cost < best[0]:
                best = cost, s, e
    joints = best[1], best[2], wrist, tip
    return tuple(j[::-1] for j in joints) if flat else joints


# ------------------------------------------------------------------ all the points

ROWS = ("crown", "brow_inner", "iris", "nose_base", "mouth_middle", "chin", "neck", "shoulder", "armpit", "waist", "crotch",
        "knee", "ankle", "sole")
HEAD = {p["key"] for p in character.POINTS if p["group"] == "head"} | {"crown", "neck"}


def folded(style, key):
    """A style's point: (from the middle, row, ahead of the side view's zero, its row there)."""
    p, v = style["points"][key], style["views"]
    side = p.get("side")
    x, y = (0.0, p["middle"][1]) if "middle" in p else ((p["right"][0] - p["left"][0]) / 2, (p["left"][1] + p["right"][1]) / 2) if "left" in p else (None, None)
    ahead = None if side is None else (side[0] - v["side"]["zero"]) * v["side"].get("facing", 1)
    return x, y if y is not None else side[1], ahead


class Sheet:
    """Everything measured in the pictures: the figures, the face, the arms. One picture with all views, or one each;
    a back view is not needed."""
    def __init__(self, front, side=None, back=None, gapes=True):
        found = [figures(front)] + ([figures(side)] if side is not None else [])
        width = lambda f: f.x1 - f.x0
        if not found[0] or side is not None and not found[1]:
            raise Unread(NOBODY)
        if side is None and len(found[0]) < 2:
            raise Unread(ALONE)
        self.s = min(found[0], key=width) if side is None else found[1][0]
        front_width = max(width(f) / f.tall for f in found[0] if f is not self.s) if side is None else width(found[0][0]) / found[0][0].tall
        if width(self.s) / self.s.tall > NARROW * front_width:
            raise Unread(NO_SIDE)
        middle = lambda a, b: np.median([sum(q) for y in np.arange(a, b, .005) if (q := self.s.extent(self.s.tall * y))] or [0])
        self.facing = 1 if middle(.97, .99) >= middle(.82, .9) else -1          # toes stand ahead of the shin
        if self.facing < 0:
            self.s.flip()
        views, why = [f for f in found[0] if f is not self.s], None
        # The hem of a jacket may stand out like a chin, over what is as clear a pair as the eyes: then no face
        # is found there, and the next likely one is looked at
        for view, chin in self.shows_face(views if side is None else found[0][:1]):
            self.others = [f for f in views if f is not views[view]]
            self.f = views[view]
            if side is None and abs(self.f.tall - self.s.tall) < .06 * self.f.tall:
                # One sheet: the views stand on one floor at one scale, hair may end higher in one of them
                tall = max(self.f.tall, self.s.tall)
                for g in (self.f, self.s):
                    g.taller(front, tall)
            self.k = self.f.tall / self.s.tall          # side view -> front view
            try:
                self.face = Face(self.f, self.s, chin, gapes)
                break
            except Unread as e:
                why = why or e
        else:
            raise why
        if side is not None:
            # Two pictures: both chins lie at one height, which tells their scales better than the hair does
            k = (self.f.tall - self.face.chin - CHIN * self.face.unit) / chin
            self.f.taller(front, max(self.f.tall, round(k * self.s.tall)))
            self.s.taller(side, max(self.s.tall, round(self.f.tall / k)))
            self.k = self.f.tall / self.s.tall
            self.face = Face(self.f, self.s, chin, gapes)
        for g in figures(back)[:1] if back is not None else []:
            # From behind it is as tall as it was from the front, before that was made taller
            g.taller(back, round(g.tall * self.f.tall / self.f.own))
            self.others.append(g)

    def share(self, of):
        """One of the shares above for this figure, in pixels."""
        e = self.face
        return float(np.interp((self.f.tall - e.chin) / e.unit, TALL, of)) * e.unit

    def held_out(self):
        return held_out(self.f, self.face.zero, (self.share(BESIDE), self.face.iris + self.share(SHOULDER)))

    def arms(self):
        """Both arms' lines: by rows where they hang, by columns where they are held out (`flat`)."""
        f, e, self.flat = self.f, self.face, self.held_out()
        return [level_line(f, e.zero, sx, e.chin, e.unit) if self.flat else arm_line(f, e.zero, sx, e.chin + .1 * e.unit) for sx in (-1, 1)]

    def shows_face(self, views):
        """Which one may be the front view, and how high above the soles the chin is: where the side view has
        plain skin over a chin, the front view has a clear pair of eyes. The likeliest first."""
        tall, found = self.s.tall, []
        for chin in chins(self.s):
            p = Profile(self.s, chin)
            if tall - chin < LOW * p.unit:
                continue
            for i, g in enumerate(views):
                k = 1 if abs(g.tall - tall) < .06 * tall else g.tall / tall     # at one scale hair may end higher in one of them
                nose, unit = g.tall - (tall - p.nose) * k, p.unit * k
                clear = pair(g.a, unlike(g.a[:int(nose + unit)], p.skin), nose, unit)[0] - 1.5 * p.mixed
                found.append((clear, i, tall - chin))
        if not found:
            raise Unread(NO_CHIN)
        return [q[1:] for q in sorted(found, key=lambda q: -q[0])]

    def covered(self, style):
        """Hair or clothes hide the body, which facet.py then builds from the marks. Not so with a bald head
        and arms held out, even in a suit, unless the legs part far lower than the style's: under a
        skirt or a coat."""
        f, e = self.f, self.face
        off, top = unlike(f.a, e.skin) > SKIN, slice(int(.03 * f.tall), int(e.iris - .7 * e.unit))
        if off[top][f.on[top]].mean() > .5:
            return True
        if not self.held_out():
            return bool(off[f.on].mean() > .5)
        m, (crotch, chin, sole) = int(round(e.zero)), (folded(style, k)[1] for k in ("crotch", "chin", "sole"))
        ground = [a for a, b in runs(~f.on[int(e.chin):, max(m - 2, 0):m + 3].any(1)) if b - a > LINE * f.tall]
        return not ground or bool(ground[0] / (f.tall - e.chin) > (crotch - chin) / (sole - chin) + SKIRT)

    def worn(self):
        """The colours of the top and the back of the head: the hair, or what covers it."""
        e, c = self.face, []
        for g, k in ((self.f, 1), (self.s, self.k)):
            on = opened(g.on[:int((e.iris - .55 * e.unit) / k)], .3 * e.unit / k)
            c.append(g.a[:len(on)][on & (unlike(g.a[:len(on)], e.skin) > .06)])
        return palette(np.concatenate(c), 12) if sum(map(len, c)) > 200 else np.array([[255.0, 0, 255]])

    def ears(self, beside, behind_nose):
        """The ears' outermost point: (from the middle, row) in the front view and (behind the
        nose, row) in the side view, or None where hair covers them; and whether they are pointed. `beside`, `behind_nose`: where the
        ear's top meets the head, from the middle and behind the nose, in units."""
        e, hair = self.face, self.worn()
        rows, colours = slice(int(e.iris - .9 * e.unit), int(e.iris + .6 * e.unit)), e.shades()        # an ear is hollow
        skin = lambda a: ((d := unlike(a, colours)) < SKIN) & (d < unlike(a, hair))
        def tip(on, drawn, x, near, head):
            """The farthest skin of a patch that is large enough and begins close to the head."""
            numbers, best, rim = patches(on), None, None
            for n in range(1, numbers.max() + 1):
                part = numbers == n
                if part.sum() < .03 * e.unit ** 2 or np.where(part, x, 9e9).min() > near:
                    continue
                far = np.sort(np.where(part, x, 0).max(1))[-2]
                if best is None or far > best[0]:
                    ends = np.nonzero((np.where(part, x, 0) > far - .04 * e.unit).any(1))[0]
                    best = far + .5, ends.mean(), (np.where(part, x, 0) > far - .12 * e.unit).any(1).sum() / e.unit
                    rim = np.where(part, x + .5, 0).max(1)
            if best is None or best[0] < head * e.unit:         # nothing, or only the cheek
                return None
            if best[0] > (head + LONG) * e.unit and best[2] < BLUNT:        # the point of a long ear is too thin to show its colour
                y = int(best[1])
                line = np.where(drawn, x, 0).max(1)[max(y - int(.35 * e.unit), 0):y + int(.1 * e.unit)]
                if best[0] < line.max() < best[0] + .35 * e.unit:
                    best = line.max() + .5, max(y - int(.35 * e.unit), 0) + np.nonzero(line > line.max() - 2)[0].mean(), best[2]
            return best[0], rows.start + .5 + best[1], best[2], rim
        x = np.arange(self.f.a.shape[1]) + .5 - e.zero
        found = [tip(skin(self.f.a[rows]) & self.f.on[rows] & (x * sx > (beside - .15) * e.unit), self.f.on[rows], x * sx, (beside + .4) * e.unit, beside)
                 for sx in (-1, 1)]
        front = [q for q in found if q]
        # Its edge in the front view, on both sides together: (rows, how far from the middle)
        rims = np.array([q[3] for q in front])
        self.ear_rim = None
        if len(front) == 2 and (seen := (rims > 0).all(0) & (np.abs(rims[0] - rims[1]) < .12 * e.unit)).any():
            self.ear_rim = np.nonzero(seen)[0] + rows.start + .5, rims[:, seen].mean(0)
        if len(front) == 2 and abs(front[0][0] - front[1][0]) > .1 * e.unit:
            front = [max(front)]                # an ornament cuts the other one short
        k, p = self.k, e.profile
        back = slice(int(rows.start / k), int(rows.stop / k))
        behind = (p.edge[p.nose] - np.arange(self.s.a.shape[1]) - .5) * k
        side = tip(skin(self.s.a[back]) & self.s.on[back] & (behind > (behind_nose - .35) * e.unit), skin(self.s.a[back]), behind, (behind_nose + .2) * e.unit, 0)
        if side and side[0] > behind[self.s.on[int(side[1] / k)]].max() - .06 * e.unit:         # the back of a bald head
            side = None
        ends = [q[2] for q in front] or [side[2]] if front or side else [1]
        return np.mean([q[:2] for q in front], 0) if front else None, side and side[:2], min(ends) < BLUNT

    def jaw(self, rows, rouge=False):
        """How far the lower face's skin reaches on both sides alike, in rows of the front view;
        elsewhere, and beside the eyes and a blush, nan. `rouge`: painted cheeks are skin."""
        e, out = self.face, np.full(len(rows), np.nan)
        off = unlike(e.f.a[:len(e.off)], e.shades())
        for i, r in enumerate(np.asarray(rows).astype(int)):
            if not max(e.mouth - .3 * e.unit, max(q["bottom"] for q in e.eyes) + .06 * e.unit) < r < e.chin - .06 * e.unit:
                continue
            reach = []
            for sx in (-1, 1):
                dx = .25 * e.unit
                if e.gape and e.gape["row"][0] - 2 < r < e.gape["row"][-1] + 2:         # past an open mouth
                    dx = max(dx, e.corner + .1 * e.unit)
                while dx < 1.2 * e.unit and (off[r, e.at(sx, dx + 1)] < SKIN + .02 or rouge and e.rouge[r, e.at(sx, dx + 1)]) and e.f.on[r, e.at(sx, dx + 1)]:
                    dx += 1
                reach.append(dx + 1)
            blush = not rouge and any(e.rouge[r, e.at(sx, d + .02 * e.unit)] for sx, d in zip((-1, 1), reach))
            if abs(reach[0] - reach[1]) < .06 * e.unit and not blush:
                out[i] = np.mean(reach)
        return out

    def large(self, style):
        """How much larger the head is than the style's with the same distance from the eyes to the
        chin: by the width of the lower face. (Some faces are short and wide; a few percent are only
        the jaw's own form.)"""
        share = self.jaw(self.face.iris + JAW * self.face.unit) / self.face.unit / style["jaw"]
        share = share[~np.isnan(share)]
        more = float(np.median(share)) - 1 if len(share) > 2 else 0
        if style.get("human"):      # a beard hides the jaw, and people's heads differ less
            more = np.clip(more, -HUMAN, HUMAN)
        return 1 + more ** 5 / (more ** 4 + JAWS ** 4)

    def crown(self, share):
        """The top of the skull. Hair stands out from it: under hair it lies where the base's head has
        it (`share`: above the eyes, in units), as far as the hair leaves room for it there. What
        rises far above that is no hair on the skull: a bun, the bow of a pony tail, a hat."""
        e, (g, k) = self.face, (self.s, self.k)
        on = opened(closed(g.on[:int((e.iris + .5 * e.unit) / k)], CRACK * e.unit / k), .75 * e.unit / k)
        if not on.any():
            return e.iris - share * e.unit
        top = np.nonzero(on.any(1))[0][0]
        skull, want = on[:int((e.iris - .6 * e.unit) / k)], e.iris - share * e.unit
        # Fair hair is as light as skin: only the head's size tells it from a bald one
        bald = np.median(unlike(g.a[:len(skull)], e.skin)[skull]) < .6 * SKIN and want - top * k < .05 * e.unit
        if bald:
            return top * k
        over = (want - top * k) / e.unit                # how far the hair rises above the base's skull
        higher = min(over - HAIR[1], HIGHER, 2 * HIGHER + HAIR[1] - over)
        row = want - e.unit * (min(over - HAIR[0], 0) if over < HAIR[1] else max(higher, 0))
        # Horns hide the top of the hair in the side view: the front one shows it between them
        front = opened(closed(self.f.on[:int(e.iris + .5 * e.unit)], CRACK * e.unit), .75 * e.unit)
        front = front[:, e.at(-1, .2 * e.unit):e.at(1, .2 * e.unit) + 1]
        return float(max(row, np.median(front.argmax(0)) + HAIR[0] * e.unit) if front.any(0).all() else row)

    def likeness(self, style):
        """How far the eyes, and the body's height against the face's, are from a style's."""
        e = self.face
        at = lambda k: folded(style, k)
        unit = at("chin")[1] - at("iris")[1]
        tall = np.mean([q["bottom"] - q["top"] for q in e.eyes]) / e.unit
        return (abs(tall - (at("eye_bottom")[1] - at("eye_top")[1]) / unit) / .08
                + abs(np.mean([q["iris"] for q in e.eyes]) / e.unit - at("iris")[0] / unit) / .06
                + abs(np.log((self.f.tall - e.chin) / e.unit * unit / (at("sole")[1] - at("chin")[1]))) / .35)

    def as_tall(self, keys, styles):
        """Those of the styles that are chibi, if the figure is, else the others: what makes a chibi is the
        body, however large the eyes are. All of them, if there is none of its kind."""
        def short(k):
            at = lambda n: folded(styles[k], n)[1]
            return at("sole") - at("chin") < SHORT * (at("chin") - at("iris"))
        mine = self.f.tall - self.face.chin < SHORT * self.face.unit
        return [k for k in keys if short(k) == mine] or keys

    def points(self, style, by_trunk=True):
        """All the points, in the picture, with the views they belong to: what the picture shows,
        and the rest as the style's body has it."""
        f, s, e, base = self.f, self.s, self.face, {k: folded(style, k) for k in style["points"]}
        old = {k: base[k][1] for k in ROWS}
        unit = old["chin"] - old["iris"]
        rows = {"iris": e.iris, "nose_base": e.nose, "mouth_middle": e.mouth, "chin": e.iris + e.unit, "sole": float(f.tall)}
        large = self.large(style)
        rows["crown"] = self.crown(large * (old["iris"] - old["crown"]) / unit)
        if e.flat:          # no shade tells where the nose ends: as far below its tip as the style's
            rows["nose_base"] = max(e.profile.nose * self.k + (old["nose_base"] - base["nose_tip"][1]) / unit * e.unit,
                                    np.mean([q["bottom"] for q in e.eyes]) + .01 * e.unit)
        if e.gape:          # the lips' line lies in the opening, as far under the nose as the base has room for it
            t = (old["mouth_middle"] - old["nose_base"]) / (old["chin"] - old["nose_base"])
            rows["mouth_middle"] = float(np.clip(rows["nose_base"] + t * (rows["chin"] - rows["nose_base"]), *e.gape["row"][[0, -1]]))
        (x0, y0, _), (x1, y1, _) = (np.multiply(base[k], (large, 1, 0)) / unit * e.unit for k in ("brow_inner", "brow_outer"))
        # A line that lies nearer to the eye than a third of the way is the fold of its lid, or hair
        near = (base["eye_top"][1] - old["brow_inner"]) / unit * e.unit / 3
        seen = [b for b, q in zip(e.brows, e.eyes) if len(b) and q["top"] - b[:, 1:].mean() > near]
        brows, glimpse = [b for b in seen if len(b) > .3 * (x1 - x0)], e.glimpse
        if not brows and seen:      # a piece between strands of hair
            glimpse = max(seen, key=len).mean(0)
            glimpse = glimpse[0], glimpse[1:].mean()
        rows["brow_inner"] = np.mean([b[0, 1:].mean() for b in brows]) if brows else e.iris - (old["iris"] - old["brow_inner"]) / unit * e.unit
        if glimpse:                 # as the style has them, but so high that what is seen of them fits
            t = np.clip((glimpse[0] - x0) / (x1 - x0), 0, 1)
            rows["brow_inner"] = float(glimpse[1] - t * (y1 - y0) + ARCH * (x1 - x0) * 4 * t * (1 - t))
        rows["neck"], rows["shoulder"] = e.chin + self.share(NECK), e.iris + self.share(SHOULDER)
        lines, beside, human = self.arms(), self.share(BESIDE), style.get("human", False)
        if human:           # people's shoulders are as broad as the base's: clothes and a small face do not tell it
            beside = base["shoulder"][0] * (rows["sole"] - rows["chin"]) / (old["sole"] - old["chin"])
        pit, trunk = self.underarm(rows["shoulder"]) if self.flat and by_trunk else (None, None)
        seen = not human and pit is not None and OUTSIDE * trunk < NARROWER * beside         # a trunk narrower than the head lets expect
        arm = self.arm = arm_joints(lines, e.unit, (OUTSIDE * trunk if seen else beside, rows["shoulder"]), self.share(HAND), self.flat)
        rows["shoulder"] = float(arm[0][1])
        rows["armpit"] = rows["shoulder"] + self.share(ARMPIT) - self.share(SHOULDER)
        if pit is not None and rows["shoulder"] < pit < rows["armpit"]:
            rows["armpit"] = float(pit)
        reach = sum(np.hypot(*(b - a)) for a, b in zip(arm, arm[1:])) - (beside - arm[0][0] if seen else 0)
        rows["crotch"] = rows["shoulder"] + self.share(CROTCH) / e.unit * reach
        if human:           # and their legs as long
            rows["crotch"] = rows["sole"] - (old["sole"] - old["crotch"]) * (rows["sole"] - rows["chin"]) / (old["sole"] - old["chin"])
        # No lower than where the picture shows the ground between the legs
        m = int(round(e.zero))
        top = int(rows["armpit"])
        clear = [top + a for a, b in runs(~f.on[top:, m - 1:m + 2].any(1))
                 if b - a > LINE * f.tall and top + a > rows["crotch"] - EARLY * e.unit]
        if clear and clear[0] < rows["crotch"]:
            rows["crotch"] = float(clear[0])
        share = lambda k, a, b: rows[a] + (old[k] - old[a]) / (old[b] - old[a]) * (rows[b] - rows[a])
        rows["waist"] = share("waist", "shoulder", "crotch")
        rows["knee"], rows["ankle"] = (share(k, "crotch", "sole") for k in ("knee", "ankle"))
        self.rows = rows
        row = lambda y: float(np.interp(y, [old[k] for k in ROWS], [rows[k] for k in ROWS]))
        # Sizes: the head's, and the body's from shoulders and trunk
        head = large * e.unit / unit
        tall = (rows["crotch"] - rows["shoulder"]) / (old["crotch"] - old["shoulder"])
        self.head, self.body = head, arm[0][0] / base["shoulder"][0] if seen else (arm[0][0] / base["shoulder"][0] + tall) / 2
        # The side view's zero line stands over the feet as in the style; the face where the picture has it
        shoe = [s.extent(y) for y in range(int(s.tall * .93), s.tall - 1)]
        heel, toe = min(q[0] for q in shoe if q) * self.k, max(q[1] for q in shoe if q) * self.k
        old_heel, old_toe = base["heel"][2], base["toe"][2]
        self.side_zero = heel - old_heel * (toe - heel) / (old_toe - old_heel)
        nose = e.profile.edge[e.profile.nose] * self.k - self.side_zero
        self.lean = nose - base["nose_tip"][2] * head       # how far ahead the head is held
        place = {}
        for k, (x, y, ahead) in base.items():
            size = head if k in HEAD else self.body
            t = 1.0 if k in HEAD else float(np.clip((rows["crotch"] - row(y)) / (rows["crotch"] - rows["neck"]), 0, 1))
            place[k] = [None if x is None else x * size, row(y), None if ahead is None else ahead * size + t * self.lean]
        eye = lambda k: float(np.mean([q[k] for q in e.eyes]))
        place["eye_inner"][0], place["eye_outer"][0], place["iris"][0] = eye("inner"), eye("outer"), eye("iris")
        place["eye_top"][0] = place["eye_bottom"][0] = eye("iris")
        place["eye_top"][1], place["eye_bottom"][1] = eye("top"), eye("bottom")
        for k, (i, pick) in {"brow_inner": (0, min), "brow_outer": (-1, max)}.items():
            if brows:
                b = pick((b[i] for b in brows), key=lambda b: b[0])
                place[k][:2] = [b[0] + .5, rows["brow_inner"] if i == 0 else b[1:].mean()]
        place["mouth_corner"][:2] = [e.corner, rows["mouth_middle"]]
        for k, p in zip(("shoulder", "elbow", "wrist", "fingertip"), arm):
            place[k][0], place[k][1] = p
        hand = self.end_on(arm[3][1]) if self.flat else None
        if hand is not None and abs(hand - place["shoulder"][2]) > OFF * e.unit:
            place["shoulder"][2] = hand
        place["chest"][1] = max(rows["armpit"] + .02 * e.unit, rows["shoulder"] + self.share(CHEST) - self.share(SHOULDER))
        for k, y in (("nose_tip", e.profile.nose), ("chin", e.profile.chin - 2)):
            place[k][2] = e.profile.edge[y] * self.k - self.side_zero
        place["nose_tip"][1] = e.profile.nose * self.k
        beside, behind = base["ear_top"][0] / unit * large, (base["nose_tip"][2] - base["ear_top"][2]) / unit * large
        front, side, pointed = self.ears(beside, behind)
        self.long_ears = pointed and bool(front is not None and front[0] > (beside + LONG) * e.unit or side and side[0] > (behind + LONG + .15) * e.unit)
        own = tuple(((base[k][0] - base["ear_top"][0]) / unit, (base[k][1] - old["iris"]) / unit, (base["nose_tip"][2] - base[k][2]) / unit)
                    for k in ("ear_top", "ear_outer", "ear_bottom"))
        kind = lambda long: EARS["long"] if long else EARS["round"] if style.get("build") == "facet" else own
        wide = base["ear_top"][0] / unit - kind(base["ear_outer"][0] - base["ear_top"][0] > LONG * unit)[0][0]
        for k, (x, y, back) in zip(("ear_top", "ear_outer", "ear_bottom"), kind(self.long_ears)):
            place[k] = [(wide + x) * large * e.unit, e.iris + y * large * e.unit, nose - back * large * e.unit]
        if front is not None:
            place["ear_outer"][:2] = front
        if side:
            place["ear_outer"][2] = nose - side[0]
        if style.get("human"):
            self.human(place, base, unit)
        return self.in_picture(style, place)

    def human(self, place, base, unit):
        """Real people are alike: in a small face wrinkles, a beard or the shade beside the nose are easily taken for
        a part of an eye or an ear. What is measured counts only as far as people differ; else it is as in the base."""
        e, u, size = self.face, self.face.unit, self.head
        near = lambda v, want, most: float(np.clip(v, want - most * u, want + most * u))
        x = place["iris"][0] = near(place["iris"][0], base["iris"][0] * size, .04)
        y = np.mean([place["eye_top"][1], place["eye_bottom"][1]])
        for k in ("eye_inner", "eye_outer", "eye_top", "eye_bottom"):
            dx, dy = (base[k][i] - base["iris"][i] for i in (0, 1))
            place[k][0] = near(place[k][0], x + dx * size, .02) if k in ("eye_inner", "eye_outer") else x
            place[k][1] = near(place[k][1], y + dy / unit * u, .02)
        for k in ("brow_inner", "brow_outer"):
            want = base[k][0] * size, y + (base[k][1] - base["iris"][1]) / unit * u
            place[k][:2] = [near(place[k][i], want[i], .06) if abs(place[k][i] - want[i]) < .12 * u else want[i] for i in (0, 1)]
        tip = place["nose_tip"][1]
        place["nose_base"][1] = self.rows["nose_base"] = near(place["nose_base"][1], tip + (base["nose_base"][1] - base["nose_tip"][1]) / unit * u, .03)
        place["mouth_corner"][0] = near(place["mouth_corner"][0], base["mouth_corner"][0] * size, .05)
        place["mouth_corner"][1] = place["mouth_middle"][1] = near(place["mouth_middle"][1], y + (base["mouth_middle"][1] - base["iris"][1]) / unit * u, .05)
        for k in ("ear_top", "ear_outer", "ear_bottom"):
            want = base[k][0] * size, y + (base[k][1] - base["iris"][1]) / unit * u, place["nose_tip"][2] - (base["nose_tip"][2] - base[k][2]) * size
            place[k] = [near(v, w, .08) for v, w in zip(place[k], want)]

    def underarm(self, shoulder):
        """Under level arms the trunk is in plain sight: (the row where it comes out below them, half its
        width there), clothes and all. (None, None) where nothing narrows."""
        f, u, x = self.f, self.face.unit, np.arange(self.f.on.shape[1] + 1) - self.face.zero
        wide = []
        for y in range(int(shoulder), min(int(shoulder + 1.6 * u), f.tall)):
            part = next(((x[a], x[b]) for a, b in runs(f.on[y], FLAW * f.tall) if x[a] < 0 < x[b]), (0, 0))
            wide.append(min(-part[0], part[1]))
        wide = np.array(wide)
        least = np.array([wide[i:i + max(int(.4 * u), 3)].min() for i in range(len(wide))])       # over the next rows
        out = np.nonzero((wide < 1.25 * least) & (wide < .5 * wide[:3].max()) & (wide > .3 * u))[0]
        if not len(out):
            return None, None
        i = out[0]
        return shoulder + i, float(np.median(wide[i:i + max(int(.15 * u), 3)]))

    def end_on(self, row):
        """How far ahead a level arm lies: the side view looks straight at its hand, a spot of bare skin round
        the arm's row. None where a glove or a sleeve hides that."""
        s, u, k = self.s, self.face.unit, self.k
        y0, y1 = (int(np.clip((row + t * u) / k, 0, s.tall)) for t in (-.8, .8))
        bare = closed((unlike(s.a[y0:y1], self.face.shades()) < SKIN) & s.on[y0:y1], .03 * u / k)      # lines are drawn between the fingers
        spots, found = patches(bare), []
        for n in np.unique(spots[spots > 0]):
            y, x = np.nonzero(spots == n)
            if abs((y.mean() + y0) * k - row) < .3 * u and np.ptp(y) * k < .8 * u and np.ptp(x) * k < u:       # else a bare trunk
                found.append((len(y), (x.mean() + .5) * k - self.side_zero))
        found = [q for q in found if q[0] > .25 * max(found)[0]]
        area = sum(n for n, _ in found)
        return sum(n * z for n, z in found) / area if area * k * k > .06 * u * u else None

    def in_picture(self, style, place):
        f, s, e = self.f, self.s, self.face
        x = lambda q: round(float(f.x0 + e.zero + q), 1)
        y = lambda q: round(float(f.y0 + q), 1)
        z = lambda q: round(float(s.column((self.side_zero + q) / self.k)), 1)
        ys = lambda q: round(float(s.y0 + q / self.k), 1)
        points = {}
        for k, slots in style["points"].items():
            dx, row, ahead = place[k]
            points[k] = {n: [x(dx * {"left": -1, "right": 1, "middle": 0}[n]), y(row)] if n != "side" else [z(ahead), ys(row)] for n in slots}
        box = lambda g: [g.x0, g.y0, g.x1, g.y1]
        rows = self.rows
        half = e.unit
        front = {"box": box(f), "crown": y(rows["crown"]), "neck": y(rows["neck"]), "crotch": y(rows["crotch"]), "sole": y(rows["sole"]),
                 "zero": x(0), "left": x(-half), "right": x(half)}
        side = {"box": box(s), "crown": ys(rows["crown"]), "neck": ys(rows["neck"]), "crotch": ys(rows["crotch"]), "sole": ys(rows["sole"]),
                "zero": z(0), "left": min(z(-half), z(half)), "right": max(z(-half), z(half)), "facing": self.facing}
        views = {"front": {"zero": front["zero"], "measure": front},
                 "side": {"zero": side["zero"], "facing": self.facing, "measure": side}}
        if self.others:             # for compare.py: the back view stands on the middle of its feet
            g = self.others[0]
            feet = [g.extent(y) for y in range(int(g.tall * .9), g.tall - 1)]
            views["back"] = {"zero": round(float(g.x0 + (min(q[0] for q in feet if q) + max(q[1] for q in feet if q)) / 2), 1)}
        return views, points


# ------------------------------------------------------------------ a character of it

def cut(a):
    """Whether the edge of a picture cuts a figure off."""
    h, w = a.shape[:2]
    return any(edge.sum() > LINE * g.tall for g in figures(a) for near, edge in (
        (g.x0 <= 1, g.on[:, 0]), (g.x1 >= w - 1, g.on[:, -1]), (g.y0 <= 1, g.on[0]), (g.y1 >= h - 1, g.on[-1])) if near)


def colourless(a):
    """Whether the figures have no colours, by which skin is told from hair and clothes."""
    return all(np.percentile(np.ptp(g.a[g.on], 1), 90) < 12 for g in figures(a))


def read(front, side, styles, wanted=None):
    """What goes into character.json: the style (`wanted`, or the likeliest of `styles`), the views and
    the points. For a bare figure only where its views stand: its outline tells more (web/measure.js)."""
    try:
        see = Sheet(front, side)
    except Exception as why:
        if str(why) in (NOBODY, ALONE):
            raise
        raise Unread(CUT) if any(cut(a) for a in (front, side) if a is not None) else Unread(GREY) if colourless(front) else why
    if colourless(front):
        raise Unread(GREY)
    # A man's body and a woman's look alike under clothes: of two in one style only one is ever guessed
    likeliest = lambda styles: min(see.as_tall([k for k in styles if styles[k].get("auto", True)], styles), key=lambda k: see.likeness(styles[k]))
    key, every = likeliest(styles), {**styles_of_the_program(), **styles}
    if not see.covered(every[likeliest(every)]):
        return {"views": {v: {"zero": (g.x0 + g.x1) / 2} for v, g in (("front", see.f), ("side", see.s))}}
    key = wanted or key
    if key not in styles:
        raise Bodiless("รูปนี้มีผมหรือชุด แต่สไตล์ที่เลือกยังไม่มี Base Mesh ในโปรแกรมนี้ ใช้ได้เฉพาะรูปหัวโล้น ชุดรัดรูป: เลือก Style เป็น Auto แล้วสร้างใหม่")
    views, points = see.points(styles[key])
    found = {"style": key, "dressed": True, "views": views, "points": points}
    # As they were placed before the trunk under level arms was measured, and before an open mouth was seen
    # (see renew() in studio/app.js)
    old = [(gapes, by_trunk) for gapes in (True, False)[:1 + bool(see.face.gape)] for by_trunk in (True, False)[:1 + bool(see.flat)]][1:]
    if old:
        found["was"] = [Sheet(front, side, gapes=g).points(styles[key], by_trunk=t)[1] for g, t in old]
    return found


def styles_of_the_program():
    """All of them, also those without a body of their own here: a bald figure needs none."""
    return {f.stem: json.loads(f.read_text("utf8")) for f in sorted((character.HERE / "styles").glob("*.json"))}


def based():
    """The styles whose own body can be moved onto a picture (facet.py). `jaw`: half the width of the
    lower face at JAW, in units. Of a style that was saved from a character it is as much wider than
    its body's as the head is higher."""
    found = {f.stem: json.loads(f.read_text("utf8")) for f in sorted(character.STYLES.glob("*.json"))}
    rise = lambda s: (folded(s, "iris")[1] - folded(s, "crown")[1]) / (folded(s, "chin")[1] - folded(s, "iris")[1])
    out = {}
    for key, style in found.items():
        if body := character.base(key, style):
            own = json.loads((character.HERE / "styles" / f"{body}.json").read_text("utf8"))
            out[key] = {**style, "jaw": np.array(own["jaw"]) * rise(style) / rise(own)}
    return out


def main():
    import argparse
    import shutil
    from pathlib import Path

    import mark
    import studio
    styles = based()
    args = argparse.ArgumentParser()
    args.add_argument("picture", type=Path)
    args.add_argument("side", type=Path, nargs="?")
    args.add_argument("back", type=Path, nargs="?")
    args.add_argument("--save", metavar="ID")
    args.add_argument("--style", choices=styles)
    args = args.parse_args()
    folder = character.CHARACTERS / (args.save or "")
    if args.save and folder.exists():
        sys.exit(f"{folder} is there already")
    try:
        found = read(studio.pixels(args.picture), args.side and studio.pixels(args.side), styles, args.style)
    except Unread as why:
        sys.exit(str(why))
    if "points" not in found:
        sys.exit("a bare figure: make it with Base Mesh Studio, or mark it with mark.py")
    files = {"front": args.picture, "side": args.side} if args.side else {"image": args.picture}
    if args.back:
        files["back"], found["views"]["back"] = args.back, {}
    names = {name: name + mark.image_kind(file.read_bytes()) for name, file in files.items()}
    for view in found["views"]:
        found["views"][view]["image"] = names.get(view) or names.get("image") or names["front"]
    data = {"format": "sculpt-character", "version": 1, "title": args.save or args.picture.stem,
            "height": styles[found["style"]]["height"], **found}
    print(found["style"])
    for key, p in found["points"].items():
        print(f"  {key:13s}", "  ".join(f"{n} {x:.0f},{y:.0f}" for n, (x, y) in p.items()))
    for q in character.check(data):
        print(f"  {q['level']}: {q['text']}")
    if args.save:
        folder.mkdir(parents=True)
        for name, file in files.items():
            shutil.copyfile(file, folder / names[name])
        mark.write_json(folder / "character.json", data)
        print(f"{folder} made; next: python make_character.py {args.save}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
