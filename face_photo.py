"""The face of a style of real proportions ("human" in its file): the picture's own, not drawn anew as shapes.

A real face is made of soft shades, which no flat shapes stand for. The picture's pixels between the hairline,
the ears and the chin are laid on the model where they are. Hair is left out, and the colours run
into the model's skin all round, so that no edge shows. Used by facet.py in place of face_trace.py.
"""
import numpy as np

from assemble import png, sample
from sheet import SKIN, patches, soft, unlike

WIDE = 0.9          # so far out, in shares of the head's half width, the picture reaches at most
FADE = 0.12         # and over this much, in units (eyes to chin), it runs out into the skin
SIZE = 640          # width of the image, in pixels
EVEN = 45           # the light on the picture's face may be this much brighter or darker than the skin
CRISP = 6           # rounds in which the edges that a small picture shows blurred are drawn together


def crisp(c, s):
    """Edges `s` pixels wide drawn together: what lies on the dark side of one takes from the darker neighbour, and so on."""
    for _ in range(CRISP):
        light = soft(c.mean(2), s)
        gy, gx = np.gradient(light)
        size = np.hypot(gx, gy) + 1e-6
        ny, nx = gx * 0 + gy / size, gx / size
        along = lambda v: np.gradient(v)[0] * ny + np.gradient(v)[1] * nx
        bend = along(along(light))
        t = np.clip(-bend / (np.abs(bend).mean() * 2 + 1e-6), -1, 1)[..., None] * np.clip(size / 1.5, 0, 1)[..., None]
        pad = np.pad(c, ((1, 1), (1, 1), (0, 0)), "edge")
        near = np.stack([pad[1:-1, 1:-1], pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
        order = near.mean(-1)
        pick = lambda k: np.take_along_axis(near, k[None, ..., None], 0)[0]
        c = c + .45 * (np.maximum(t, 0) * (pick(order.argmax(0)) - c) + np.maximum(-t, 0) * (pick(order.argmin(0)) - c))
    return c


def melted(gap, on, rounds=400):
    """What `gap` is at the edge of `on`, spread evenly over all of it (as a skin of soap would)."""
    edge = on & ~(np.roll(on, 1, 0) & np.roll(on, -1, 0) & np.roll(on, 1, 1) & np.roll(on, -1, 1))
    inside, v = on & ~edge, np.where(edge[..., None], gap, 0.0)
    v[inside] = gap[edge].mean(0) if edge.any() else 0
    for _ in range(rounds):
        v[inside] = ((np.roll(v, 1, 0) + np.roll(v, -1, 0) + np.roll(v, 1, 1) + np.roll(v, -1, 1)) / 4)[inside]
    return v


def image(see, m, skin, outline, jaw):
    """(PNG, its middle (from the middle, row), its size), in pixels of the front picture. `outline`: rows and the
    model's half width in them, without its ears; `jaw`: that of what faces ahead (nan where nothing does)."""
    f, e = see.f, see.face
    u, jaw = m.row("chin") - m.row("iris"), np.nan_to_num(jaw)
    brow = min(m.row("brow_inner"), m.row("brow_outer"))
    top, low = m.row("iris") - .85 * u, m.row("chin") + .02 * u
    half = max(np.interp(np.linspace(top, low, 40), *outline)) * WIDE
    x0, y0 = int(m.zero - half) - 2, int(top)
    a = f.a[max(y0 - f.y0, 0):int(low) + 2 - f.y0, max(x0 - f.x0, 0):int(m.zero + half) + 3 - f.x0].astype(float)
    on = f.on[max(y0 - f.y0, 0):int(low) + 2 - f.y0, max(x0 - f.x0, 0):int(m.zero + half) + 3 - f.x0]
    y0, x0 = max(y0, f.y0), max(x0, f.x0)
    y, x = np.mgrid[:len(a), :a.shape[1]] + .5
    y, dx = y + y0, np.abs(x + x0 - m.zero)
    wide = np.interp(y, *outline) * WIDE
    # Hair: unlike skin above the brows or beside the eyes, and what hangs together with it
    dark = unlike(a, e.shades()) > SKIN
    beside = max(m.at("eye_outer")[0], m.at("brow_outer")[0]) + .05 * u
    apart = dark & ((y < brow - .10 * u) | (dx > beside) & (y < m.row("mouth_middle") - .1 * u)) | ~on
    hair = apart.copy()
    for d in range(1, max(2, round(.05 * u)) + 1):          # its soft edge, and the shade it throws
        hair |= np.roll(apart, d, 0) | np.roll(apart, d, 1) | np.roll(apart, -d, 1) | np.roll(apart, -d, 0) & (y < brow - .10 * u)
    keep = (dx < wide) & ~hair & (y < low - .03 * u)
    numbers = patches(keep)
    count = np.bincount(numbers.ravel())
    count[0] = 0
    keep = numbers == count.argmax()
    # The picture's light goes over into the model's skin at the edge
    plain = np.where((unlike(a, e.shades()) < SKIN)[..., None], a, skin)
    gap = np.clip(skin - soft(plain, .05 * u), -EVEN, EVEN)
    c = a + melted(gap, keep)
    # How far inside: 0 at the edge
    r, deep = max(int(FADE * u), 2), np.zeros(keep.shape)
    now = keep.copy()
    for _ in range(r):
        deep += now
        now = now & np.roll(now, 1, 0) & np.roll(now, -1, 0) & np.roll(now, 1, 1) & np.roll(now, -1, 1)
    alpha = soft(np.clip((deep - .5) / (r - .5), 0, 1), max(.03 * u, .8)) * keep
    # and towards the jaw's edge, where the model turns away from the picture
    edge = np.minimum(np.interp(y, *outline), np.where(y > m.row("mouth_middle"), np.interp(y, outline[0], jaw), 9e9))
    alpha *= np.clip((edge - dx) / (.16 * u), 0, 1) * np.clip((low - y) / (.10 * u), 0, 1)
    c = np.where(keep[..., None], c, skin)
    # Finer, and as wide on both sides
    k = SIZE / (2 * half)
    gx, gy = np.meshgrid((np.arange(SIZE) + .5) / k - half + m.zero - x0, (np.arange(int(len(a) * k)) + .5) / k)
    big = crisp(sample(c, gx, gy), .5 * k)
    inside = (gx > 0) & (gx < a.shape[1])
    fade = np.clip(sample(alpha[..., None], gx, gy)[..., 0], 0, 1) * inside
    rgba = np.dstack([np.clip(big, 0, 255), fade * 255]).round().astype(np.uint8)
    return png(rgba), (0.0, y0 + gy.shape[0] / k / 2), (2 * half, gy.shape[0] / k)
