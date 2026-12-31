"""The three views of the picture (front | side | back): where each one shows a point of the model, how
well, and in which colour. Used by real_mesh.py (folds), real_hair.py (locks) and real_paint.py (texture).
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import character
import real

NAME = sys.argv[1]
sys.path.insert(0, str(character.CHARACTERS / NAME))
import shape  # noqa: E402

OUT = character.HOME / "out" / NAME
PHOTO = character.CHARACTERS / NAME / "image.jpg"
EYES = {"front": np.array([0.0, 0, 1]), "side": np.array([-1.0, 0, 0]), "back": np.array([0.0, 0, -1])}
RIGHT = {"front": np.array([1.0, 0, 0]), "side": np.array([0.0, 0, 1]), "back": np.array([-1.0, 0, 0])}


# ---------------------------------------------------------------- pictures

def gauss(a, s):
    return real.blur(real.blur(a, s, 0), s, 1)


def look_up(a, xy):
    """Between four pixels; pixel centres at .5."""
    x, y = np.clip(xy[:, 0] - 0.5, 0, a.shape[1] - 1.001), np.clip(xy[:, 1] - 0.5, 0, a.shape[0] - 1.001)
    i, j = x.astype(int), y.astype(int)
    f, g = x - i, y - j
    if a.ndim == 3:
        f, g = f[:, None], g[:, None]
    return (a[j, i] * (1 - f) + a[j, i + 1] * f) * (1 - g) + (a[j + 1, i] * (1 - f) + a[j + 1, i + 1] * f) * g


def cubic(a, xy):
    """Sharper than look_up: Catmull-Rom over 4 x 4 pixels."""
    if a.ndim == 2:
        return cubic(a[..., None], xy)[:, 0]
    x, y = xy[:, 0] - 0.5, xy[:, 1] - 0.5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    f, g = (x - i).astype(np.float32), (y - j).astype(np.float32)
    k = lambda t: [((-0.5 * t + 1) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1, ((-1.5 * t + 2) * t + 0.5) * t, (0.5 * t - 0.5) * t * t]
    out = 0
    for n, v in enumerate(k(g)):
        r = np.clip(j + n - 1, 0, a.shape[0] - 1)
        for m, u in enumerate(k(f)):
            out = out + a[r, np.clip(i + m - 1, 0, a.shape[1] - 1)] * (u * v)[:, None]
    return out


def spread(a, known):
    """Fills the unknown pixels from the known ones around them: averages of growing blocks."""
    h, w = known.shape
    if min(h, w) < 3:
        k = known.sum()
        return np.where(known[..., None], a, (a * known[..., None]).sum((0, 1)) / max(k, 1))
    pad = np.pad(a * known[..., None], ((0, h % 2), (0, w % 2), (0, 0)))
    count = np.pad(known.astype(np.float32), ((0, h % 2), (0, w % 2)))
    quarter = lambda v: v[::2, ::2] + v[1::2, ::2] + v[::2, 1::2] + v[1::2, 1::2]
    n = quarter(count)
    small = spread((quarter(pad) / np.maximum(n, 1)[..., None]).astype(np.float32), n > 0)
    y, x = (np.arange(h) - 0.5) / 2, (np.arange(w) - 0.5) / 2
    y, x = np.clip(y, 0, small.shape[0] - 1.001), np.clip(x, 0, small.shape[1] - 1.001)
    i, k = y.astype(int), x.astype(int)
    f, g = (y - i)[:, None, None].astype(np.float32), (x - k)[None, :, None].astype(np.float32)
    rows = small[i] * (1 - f) + small[i + 1] * f
    big = rows[:, k] * (1 - g) + rows[:, k + 1] * g
    return np.where(known[..., None], a, big).astype(np.float32)


def disc(m, r, grow=True):
    """The mask with its edge moved out (or in) by r."""
    out, n = m.copy(), int(np.ceil(r))
    for dy in range(-n, n + 1):
        for dx in range(-n, n + 1):
            if 0 < dx * dx + dy * dy <= r * r:
                s = np.roll(np.roll(m, dy, 0), dx, 1)
                out = out | s if grow else out & s
    return out


def background(a):
    """The studio wall behind the figure: a smooth surface through the columns where nobody stands."""
    h, w, _ = a.shape
    y, x = np.mgrid[0:h, 0:w]
    x, y = (x - w / 2) / (w / 2), (y - h / 2) / (h / 2)
    terms = lambda u, v: np.stack([u**i * v**j for i in range(5) for j in range(7 - i)], -1)
    clear = np.zeros((h, w), bool)
    for lo, hi in shape.CLEAR:
        clear[::3, lo:hi:2] = True
    clear[:35, ::7] = True
    t, c = terms(x[clear], y[clear]), a[clear]
    fit = np.linalg.lstsq(t, c, rcond=None)[0]
    return (terms(x, y) @ fit).astype(np.float32)


_kept = {}


def load():
    if "a" not in _kept:
        _kept["a"] = real.load_image(PHOTO).astype(np.float32)
    return _kept["a"]


def figure():
    """(which pixels show her, how much of each pixel she covers)."""
    if "fg" in _kept:
        return _kept["fg"], _kept["alpha"]
    file = OUT / "figure.npz"
    if not file.exists():
        a = load()
        b = background(a)
        d = a - b
        warm, light = (a[..., 0] - a[..., 2]) - (b[..., 0] - b[..., 2]), d.mean(-1)
        fg = (warm > 14) | (light > 28)
        low = np.arange(a.shape[0]) >= 700                          # the floor's shadow
        fg &= ~low[:, None] | (a[..., 0] - a[..., 2] > -8) | (light > 40)
        fg = np.pad(fg.astype(int), 1)
        fg = sum(np.roll(np.roll(fg, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1))[1:-1, 1:-1] >= 5
        hair = np.array([205.0, 180, 168]) - b
        np.savez_compressed(file, fg=fg, alpha=np.clip((d * hair).sum(-1) / (hair * hair).sum(-1), 0, 1).astype(np.float32))
    f = np.load(file)
    _kept["fg"], _kept["alpha"] = f["fg"], f["alpha"]
    return _kept["fg"], _kept["alpha"]


def photo(kind):
    """{view: (colours, their blur)}; everything that is not `kind` (body, limb, cloth, hair) replaced by what is round it."""
    a, fg = load(), figure()[0].astype(np.float32)
    rows, cols = np.mgrid[0:a.shape[0], 0:a.shape[1]] + 0.5
    warm = a[..., 0] - a[..., 2]
    if kind == "hair":
        known = (gauss(fg, 0.7) > 0.9) & ((gauss(fg, 1.6) >= 0.97) | (warm > 27))
    else:
        known = (gauss(fg, 1.0) > np.where(rows > 700, 0.62, np.where((kind == "limb") & (rows > 325), 0.93, 0.985))) & (warm > -14)

    def one(view):
        k = known & (rows < shape.floor(view, cols)) & ~shape.unwanted(view, cols, rows)
        if kind == "hair":
            k &= shape.hair_seen(view, cols, rows)
        if kind == "limb":                                           # her arm lies over the white cloth
            skin = (warm > 40) & (a.mean(-1) < 214) if view == "side" else warm > 28
            k &= gauss(skin.astype(np.float32), 0.9) > 0.86
        if kind == "cloth":
            k &= gauss(((warm < 24) & (a.mean(-1) > 165)).astype(np.float32), 0.9) > 0.86
        b = spread(shape.behind(a) if view == "side" and kind == "body" else a, k)
        return b, gauss(b, 4.5)
    with ThreadPoolExecutor(3) as pool:
        return dict(zip(EYES, pool.map(one, EYES)))


def inside():
    """How far inside the figure each pixel is, 0..1."""
    return np.clip((gauss(figure()[0].astype(np.float32), 1.6) - 0.6) / 0.35, 0, 1)


# ---------------------------------------------------------------- finer than the picture

class Fine:
    """Detail drawn finer than the picture's pixels, to be laid over it. Averaged back to the picture's
    pixels it is the picture again: it sharpens what is there and changes neither tone nor place."""

    def __init__(self, box, k, draw, where=None):
        a = load()
        (x0, y0, x1, y1), self.k = box, k
        self.box = box
        h, w = (y1 - y0) * k, (x1 - x0) * k
        y, x = np.mgrid[0:h, 0:w]
        xy = np.stack([x0 + (x.ravel() + 0.5) / k, y0 + (y.ravel() + 0.5) / k], 1).astype(np.float32)
        base = cubic(a, xy)
        hi = np.asarray(draw(xy, base.copy(), (h, w)), np.float32).reshape(h, w, 3)
        want = a[y0:y1, x0:x1]
        full = np.zeros_like(a)
        for _ in range(2):
            low = gauss(hi, 0.42 * k).reshape(y1 - y0, k, x1 - x0, k, 3).mean((1, 3))
            full[y0:y1, x0:x1] = want - low
            hi = hi + cubic(full, xy).reshape(h, w, 3)
        rim = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)) / (2.0 * k)
        self.add = (hi - base.reshape(h, w, 3)) * (np.clip(rim, 0, 1) * (1 if where is None else where(xy).reshape(h, w)))[..., None]

    def __call__(self, xy):
        x0, y0, x1, y1 = self.box
        out = np.zeros((len(xy), 3), np.float32)
        at = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)
        out[at] = look_up(self.add, (xy[at] - (x0, y0)) * self.k)
        return out


def grain(box, k=1):
    """Which way the strands run in a part of the picture: the two parts of the doubled angle, and how sure (0..1)."""
    x0, y0, x1, y1 = box
    m = 8
    l = gauss(load()[y0 - m:y1 + m, x0 - m:x1 + m].mean(-1), 0.6)
    gx, gy = np.gradient(l, axis=1), np.gradient(l, axis=0)
    xx, yy, xy = (gauss(v, 2.3) for v in (gx * gx, gy * gy, gx * gy))
    c, s = yy - xx, -2 * xy                                  # along the strands, not across
    n = np.hypot(c, s)
    sure = n / np.maximum(xx + yy, 1e-3)
    cut = lambda v: v[m:-m, m:-m]
    return cut(c / np.maximum(n, 1e-6) * sure), cut(s / np.maximum(n, 1e-6) * sure), cut(sure)


def strands(box, strength=0.16, seed=1):
    """draw() for hair: noise smeared along the strands the picture shows."""
    c, s, sure = grain(box)
    rng = np.random.default_rng(seed)

    def draw(xy, base, size):
        h, w = size
        at = xy - (box[0], box[1])
        turn = np.arctan2(look_up(s, at), look_up(c, at)) / 2
        vx, vy = np.cos(turn).reshape(size).astype(np.float32), np.sin(turn).reshape(size).astype(np.float32)
        noise = gauss(rng.normal(size=size).astype(np.float32), 0.6)
        total, count = noise.copy(), 1
        for way in (1, -1):
            y, x = np.mgrid[0:h, 0:w].astype(np.float32)
            dx, dy = vx * way, vy * way
            for _ in range(26):
                x, y = x + dx * 1.3, y + dy * 1.3
                i, j = np.clip(np.rint(y), 0, h - 1).astype(np.int32), np.clip(np.rint(x), 0, w - 1).astype(np.int32)
                total += noise[i, j]
                nx, ny = vx[i, j], vy[i, j]
                flip = np.where(nx * dx + ny * dy < 0, -1, 1).astype(np.float32)
                dx, dy = nx * flip, ny * flip
                count += 1
        l = total / count
        l = (l - gauss(l, 8)) / l.std()
        fine = base + (base - cubic(soft(), xy)) * 0.3
        clean = np.clip((look_up(sure, at) - 0.2) / 0.35, 0.25, 1)              # little where the strands cross
        return fine * (1 + strength * clean * np.clip(l, -2.2, 2.2).ravel())[:, None]
    return draw


def soft():
    if "soft" not in _kept:
        _kept["soft"] = gauss(load(), 1.0)
    return _kept["soft"]


# ---------------------------------------------------------------- where a point is seen

class Sight:
    """What hides what: the nearest surface in each view."""

    def __init__(self, p, t):
        self.k, self.deep = 2, {}
        for view in EYES:
            x, y, d = self.flat(view, p)
            deep = np.full((760 * self.k, 560 * self.k), -np.inf)
            real.raster(np.stack([x, y], 1), d, t, deep, np.full(deep.shape, -1))
            self.deep[view] = deep

    def flat(self, view, p):
        return (p @ RIGHT[view] + 280) * self.k, (shape.FLOOR + 30 - p[:, 1]) * self.k, p @ EYES[view]

    def __call__(self, view, p, n, slack=3.0):
        x, y, d = self.flat(view, p + n * 0.8)
        deep = self.deep[view][np.clip(y.astype(int), 0, 760 * self.k - 1), np.clip(x.astype(int), 0, 560 * self.k - 1)]
        return np.clip((d - deep + slack) / 1.5, 0, 1)


def looks(p, n, limb, sight=None, hair=False):
    """{view: (pixels, how well it shows each point 0..1, cosine)}. The picture's side is worn on both sides.
    Where no view looks straight at the skin (the flank behind the arm), front and back meet softly."""
    out, gap = {}, None
    deep_in = inside()
    for view in ("side", "front", "back"):
        q, m = p, n
        if view == "side":
            q, m = p * (1, 1, 1), n * (1, 1, 1)
            flip = p[:, 0] > 0
            q[flip, 0] *= -1
            m[flip, 0] *= -1
            if not hair:
                m = shape.inner(q, m)
        cos = m @ EYES[view]
        xy = shape.picture(view, q, limb)
        away = np.stack([m @ RIGHT[view], -m[:, 1]], 1) * ((1.2 if hair else 3.6) * (1 - np.clip(cos, -0.2, 1)) ** 2)[:, None]
        see = np.ones(len(p)) if sight is None else sight(view, q, m, 3.0 if hair or view != "side" else np.where(shape.by_ear(p), 1.0, 3.0))
        if not hair:                                                 # what hides one finger is another
            see = np.where(limb & shape.fingers(p), 1, see)
        if hair:
            good = np.clip(cos + 0.02, 0, 1) * see * shape.other_side(view, p)
        elif view == "side":
            ear, pit = shape.ear(p), shape.pit(p, n, limb) * (1 - shape.hidden(view, xy, limb))
            cos = np.where(ear, np.maximum(np.clip((n[:, 2] + 0.8) / 0.4, 0, 1), np.clip((cos + 0.1) / 0.4, 0, 1)), cos)
            see = np.where(shape.inside_out(p, n), np.clip((shape.FLOOR - p[:, 1] - 465) / 60, 0, 1), np.maximum(see, shape.open_side(p, limb)))
            good = np.clip(cos - 0.03, 0, 1) * np.where(ear, 1, see) * (1 - shape.hidden(view, xy, limb))
            good = np.maximum(good, 0.4 * pit)
            gap = 1 - np.clip(good * 4, 0, 1)
        else:
            clear, bare = shape.clear(p, limb), shape.bare(p) if view == "front" else 0.0
            e = 0.34 * gap * clear + 0.12 * bare
            away = away * (1 - np.reshape(bare, (-1, 1)))
            good = np.clip((cos - 0.03 * (1 - clear) * (1 - bare) + e) / (1 + e), 0, 1) * np.maximum(see, np.maximum(clear, bare)) * (1 - 0.6 * pit) + 1e-6
        xy = xy - away
        out[view] = xy, good * (0.02 + 0.98 * look_up(deep_in, xy)), cos
    return out
