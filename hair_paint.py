"""The strands on the hair (used by hair.py): the hairstyle's own picture, unrolled along every
piece, as LowPoly Studio's Texture Paint.

A chart is one piece's outer surface as a grid of points: u across the strands, v from root to
tip. Every pixel of a chart is a point of the surface, looked up in the picture of the view that
sees it best; where that is not hair (background, skin) the colour comes from the hair nearby, and
fine strands are drawn along v. The picture is kept as a share of the hair colour, so that
recolouring the region recolours the hair and keeps the strands.
"""
import base64

import numpy as np

SIZE = 512              # pixels, one square picture per object
LIFT = 1.28             # how much lighter than drawn
STEP = 14               # between two shades, of 255
GAP = 2                 # filled border round each chart
DENSITY = {"cap": 1.0, "sheet": 0.5, "tie": 0.4}       # share of the usual pixels per length


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def read(file):
    from PySide6.QtGui import QImage
    im = QImage(str(file)).convertToFormat(QImage.Format.Format_RGB888)
    if im.isNull():
        raise SystemExit(f"เปิดรูปผมไม่ได้: {file}")
    a = np.frombuffer(im.constBits(), np.uint8).reshape(im.height(), im.bytesPerLine())
    return a[:, :im.width() * 3].reshape(im.height(), im.width(), 3).copy()


def png(a):
    """A data URL."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QImage
    a = np.ascontiguousarray(np.clip(a, 0, 255).round().astype(np.uint8))
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 3, QImage.Format.Format_RGB888).save(buffer, "PNG", 30)
    return "data:image/png;base64," + base64.b64encode(bytes(data)).decode()


def linear(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def screen(c):
    c = np.clip(c, 0, 1)
    return 255 * np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def look_up(a, xy):
    """Between four pixels."""
    x, y = np.clip(xy[..., 0] - 0.5, 0, a.shape[1] - 1.001), np.clip(xy[..., 1] - 0.5, 0, a.shape[0] - 1.001)
    i, j = x.astype(int), y.astype(int)
    f, g = (x - i)[..., None], (y - j)[..., None]
    return (a[j, i] * (1 - f) + a[j, i + 1] * f) * (1 - g) + (a[j + 1, i] * (1 - f) + a[j + 1, i + 1] * f) * g


def blur(a, across, along):
    """Boxes of 2 n + 1 pixels, edges repeated."""
    for axis, n in ((1, across), (0, along)):
        n = min(n, a.shape[axis] - 1)
        if n > 0:
            pad = [(0, 0)] * a.ndim
            pad[axis] = (n + 1, n)
            s = np.cumsum(np.pad(a, pad, "edge"), axis)
            m = a.shape[axis]
            a = (np.take(s, range(2 * n + 1, 2 * n + 1 + m), axis) - np.take(s, range(m), axis)) / (2 * n + 1)
    return a


class Picture:
    def __init__(self, file, samples, views):
        """views: name -> function from a frame's (x or side column, row) to the picture's pixels."""
        a = read(file).astype(float)
        pick = [np.array([a[int(np.clip(round(y), 0, len(a) - 1)), int(np.clip(round(x), 0, a.shape[1] - 1))]
                          for x, y in samples[k]]) for k in ("hair", "other")]
        flat = a.reshape(-1, 3)
        colours, back = np.unique((flat // 6).astype(int) @ (1, 64, 4096), return_inverse=True)
        mid = np.stack([colours % 64, colours // 64 % 64, colours // 4096], -1) * 6 + 3.0
        far = [((mid[:, None] - p[None]) ** 2).sum(-1).min(1) for p in pick]
        mask = (far[0] < far[1])[back].reshape(a.shape[:2]).astype(float)
        self.mask = (blur(mask, 2, 2) > 0.97).astype(float)            # without the edge, which has some background in it
        colour, self.views = linear(a), views
        self.hair = colour * self.mask[..., None]
        known = colour[self.mask > 0]
        light = known @ (0.2126, 0.7152, 0.0722)
        order = np.argsort(light)
        # The region's colour: that of the bright strands. Everything else is a share of it
        self.mean = known.mean(0)
        self.base = self.mean * light[order[int(len(order) * 0.965)]] / (self.mean @ (0.2126, 0.7152, 0.0722))
        # The hair's own colour at every brightness, as a share of the region's, half way to grey:
        # so the strands suit other hair colours too
        steps = [known[i].mean(0) / self.base for i in np.array_split(order, 60)[1:-1]]
        grey = [s @ (0.2126, 0.7152, 0.0722) for s in steps]
        self.tone = np.array(grey), np.array([(s + g) / 2 for s, g in zip(steps, grey)])

    def seen(self, view, p):
        """Colour and how much of it is hair, at points of the frame."""
        xy = self.views[view](np.stack([p[..., 1 if view == "side" else 0], p[..., 2]], -1))
        m = look_up(self.mask[..., None], xy)
        return look_up(self.hair, xy) / np.maximum(m, 1e-6), m[..., 0]


    def toned(self, grey):
        """Brightness as a share of the region's -> what goes into the picture: lighter than drawn,
        as the scene's own light darkens it once more, and in few steps, for a small file."""
        x = grey * LIFT
        x = np.where(x > 0.8, 0.8 + 0.2 * np.tanh((x - 0.8) / 0.2), x)
        x = linear((screen(x) / STEP).round() * STEP)
        at, tone = self.tone
        return np.stack([np.interp(x, at, tone[:, k] / at) for k in range(3)], -1) * x[..., None]


def surface(chart, h, w):
    """Points and normals of the chart at the middles of its pixels, with the border's."""
    grid, v = chart["grid"], chart["v"]
    t = np.clip((np.arange(-GAP, h + GAP) + 0.5) / h, 0, 1)
    u = np.clip((np.arange(-GAP, w + GAP) + 0.5) / w, 0, 1) * (grid.shape[1] - 1)
    k = np.clip(np.searchsorted(v, t, "right") - 1, 0, len(v) - 2)
    f = ((t - v[k]) / np.maximum(v[k + 1] - v[k], 1e-9))[:, None, None]
    i = np.minimum(u.astype(int), grid.shape[1] - 2)
    g = (u - i)[None, :, None]
    rows = grid[k] * (1 - f) + grid[k + 1] * f
    p = rows[:, i] * (1 - g) + rows[:, i + 1] * g
    out = chart["out"]
    n = out[k] * (1 - f) + out[k + 1] * f
    return p, unit(n[:, i] * (1 - g) + n[:, i + 1] * g), u / (grid.shape[1] - 1), t


def strands(rng, h, w, u, t):
    """Fine lines from root to tip, light and dark round 0, drifting slowly to the side."""
    total = np.zeros((h, w))
    for size, strength in ((1.6, 0.6), (4.0, 0.7), (9.0, 0.5)):
        count = max(3, int(w / size) + 2)
        knots = max(2, int(h / 70) + 2)
        table = rng.normal(size=(knots, count))
        drift = np.interp(t, np.linspace(0, 1, 5), rng.normal(size=5) * 0.6)
        x = np.clip(u[None] * (count - 1) + drift[:, None], 0, count - 1.001)
        y = np.clip(t * (knots - 1), 0, knots - 1.001)
        i, j = x.astype(int), y.astype(int)[:, None]
        f, g = x - i, (y - y.astype(int))[:, None]
        f = f * f * (3 - 2 * f)
        total += strength * ((table[j, i] * (1 - f) + table[j, i + 1] * f) * (1 - g)
                             + (table[j + 1, i] * (1 - f) + table[j + 1, i + 1] * f) * g)
    return total


def painted(chart, picture, h, w, rng):
    p, n, u, t = surface(chart, h, w)
    if chart["kind"] == "tie":
        fold = 0.8 + 0.25 * np.sin(u * np.pi * 14)[None, :] * np.sin(np.pi * t)[:, None]
        return np.repeat((linear(chart["colour"]) * fold[..., None]).reshape(*fold.shape, 3), 1, 0)
    level = unit(n * (1, 1, 0) + (0, 1e-6, 0))
    facing = {"front": np.maximum(level[..., 1], 0), "back": np.maximum(-level[..., 1], 0), "side": np.abs(level[..., 0])}
    facing = {k: w_ for k, w_ in facing.items() if k in picture.views and k not in chart.get("not_from", ())}
    got = {}
    for view in facing:
        q = p if view != "back" else np.stack([p[..., 0], p[..., 1], chart["unlevel"](p[..., 2])], -1)
        got[view] = picture.seen(view, q)
    if chart["kind"] in ("lock", "sheet"):              # one view for a whole lock: two would blur each other
        score = {k: (facing[k] * (0.15 + got[k][1])).mean() for k in facing}
        best = max(score, key=score.get)
        weight = {best: np.ones(p.shape[:2])}
    else:
        weight = {k: facing[k] ** 6 + 1e-6 for k in facing}
    hair = sum(weight[k] * got[k][1] for k in weight)
    colour = sum((weight[k] * got[k][1])[..., None] * got[k][0] for k in weight)
    whole = sum(weight.values())
    sure = hair / whole
    # What is not hair takes its colour from the hair along the same strand, then from all round
    filled, known = colour / np.maximum(hair, 1e-9)[..., None], hair
    for across, along in ((0, 3), (1, 8), (2, 24), (w // 3, h // 3), (w, h)):
        c, k = blur(colour, across, along), blur(hair[..., None], across, along)
        better = (known / whole < 0.5) & (k[..., 0] / whole > 0.03)
        filled = np.where(better[..., None], c / np.maximum(k, 1e-9), filled)
        known = np.where(better, whole, known)
        if (known / whole >= 0.5).all():
            break
    c = np.where((known / whole < 0.5)[..., None], picture.mean, filled)
    if hair.max() < 0.2:                                # nowhere hair: the average
        c = np.broadcast_to(picture.mean, c.shape)
    # The pieces' own mean colours stay a little apart only: the light of the scene does the rest
    mean = c.reshape(-1, 3).mean(0)
    c = c * (picture.mean / np.maximum(mean, 1e-6)) ** 0.55
    line = strands(rng, *c.shape[:2], u, t)
    c = c * np.exp(line * (0.16 - 0.09 * sure))[..., None]
    if chart["kind"] in ("lock",):                      # its edges darker, so that locks stand apart
        c = c * (1 - 0.3 * np.abs(2 * u - 1) ** 4)[None, :, None]
    if chart["kind"] == "sheet":
        c = c * 0.62
    if "shade" in chart:
        c = c * np.interp(u, np.linspace(0, 1, len(chart["shade"])), chart["shade"])[None, :, None]
    return c


def lay_out(charts):
    """Every chart as high up as it goes, all as large as fits. Returns each chart's x, y, w, h."""
    size = []
    for c in charts:
        long = np.linalg.norm(np.diff(c["grid"].mean(1), axis=0), axis=1).sum()
        wide = np.linalg.norm(np.diff(c["grid"], axis=1), axis=2).sum(1).max()
        size.append((wide * DENSITY.get(c["kind"], 1), long * DENSITY.get(c["kind"], 1)))
    scale = 4.0
    while True:
        boxes = [(max(8, round(w * scale)), max(8, round(h * scale))) for w, h in size]
        top, at = np.zeros(SIZE, int), [None] * len(charts)     # how far down each column is taken
        for i in sorted(range(len(charts)), key=lambda i: (-boxes[i][1], -boxes[i][0])):
            w, h = boxes[i][0] + 2 * GAP, boxes[i][1] + 2 * GAP
            if w > SIZE:
                break
            y = np.lib.stride_tricks.sliding_window_view(top, w).max(1)
            x = int(y.argmin())
            if y[x] + h > SIZE:
                break
            top[x:x + w] = y[x] + h
            at[i] = (x + GAP, int(y[x]) + GAP, *boxes[i])
        else:
            return at, scale
        scale *= 0.98


def paint(charts, picture, seed=7):
    """The picture of one object, and for each of its charts the rectangle (x, y, w, h) of it."""
    at, scale = lay_out(charts)
    out = np.tile(np.array(picture.mean / picture.base), (SIZE, SIZE, 1))
    for i, (c, (x, y, w, h)) in enumerate(zip(charts, at)):
        c = {"unlevel": lambda r: r, **c}
        a = painted(c, picture, h, w, np.random.default_rng(seed + i))
        if c["kind"] != "tie":
            a = picture.toned(a / picture.base @ (0.2126, 0.7152, 0.0722))
        out[y - GAP:y + h + GAP, x - GAP:x + w + GAP] = a
    return screen(out), at, scale


def hexed(c):
    return "#" + "".join(f"{round(v):02x}" for v in screen(c))
