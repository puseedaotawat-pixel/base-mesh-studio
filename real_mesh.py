"""The fine mesh of a smooth character: python real_mesh.py <id> [--head] [--cell 0.9] -> out/<id>/fine.npz

Folds of the cloth and the edge of the top are read from the picture's light and colour (relief).
"""
import sys
import time

import numpy as np

import real
from real_views import EYES, OUT, figure, gauss, load, look_up, shape


def whites():
    """How much each pixel is white cloth (0..1), and the folds: light finer than the form."""
    a, fg = load().astype(float), figure()[0]
    white = fg & (a.min(-1) > 138) & (np.ptp(a, axis=-1) < 40)
    light = np.where(fg, a.mean(-1), 0)
    near = lambda s: gauss(light, s) / np.maximum(gauss(fg.astype(float), s), 0.05)
    folds = np.where(fg, near(0.9) - near(7.0), 0)
    return gauss(white.astype(float), 0.7), np.clip(folds, -28, 22)


def relief(p, n, limb):
    """How far each point moves out: the top's thickness, folds in the cloth."""
    white, folds = whites()
    total, share_w, share_f = np.full(len(p), 1e-6), np.zeros(len(p)), np.zeros(len(p))
    for view, eye in EYES.items():
        q, m = p.copy(), n.copy()
        if view == "side":                       # the picture's side is worn on both
            q[:, 0], m[:, 0] = -np.abs(q[:, 0]), -np.abs(m[:, 0])
        xy = shape.picture(view, q, limb)
        w = np.clip(m @ np.array(eye, float) - 0.15, 0, 1) ** 2 * (1 - shape.hidden(view, xy, limb))
        total += w
        share_w += w * look_up(white, xy)
        share_f += w * look_up(folds, xy)
    share_w, share_f = share_w / total, share_f / total
    row = shape.FLOOR - p[:, 1]
    seen = np.clip(total * 6, 0, 1)
    share_w = share_w * (1 - shape.pit(p, n, limb))
    under = (row > 232) & (row < 278) & ~limb                                   # beside the ribs, behind the arm
    cloth = np.where(under, np.maximum(share_w, 1 - seen), share_w * seen) * (row > 158) * (row < 280) * ~limb
    jeans = np.clip((row - 350) / 10, 0, 1) * np.clip((694 - row) / 6, 0, 1) * ~limb
    return 1.1 * np.clip((cloth - 0.3) / 0.4, 0, 1) + (0.075 * jeans + 0.03 * cloth) * share_f * seen


def smooth(p, t, which, times):
    """Evens out the points in `which`."""
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    count = np.bincount(e[:, 0], minlength=len(p)).clip(1)
    for i in range(times):
        mean = np.stack([np.bincount(e[:, 0], p[e[:, 1], k], len(p)) for k in range(3)], 1) / count[:, None]
        p = np.where(which[:, None], p + (mean - p) * (0.5 if i % 2 == 0 else -0.52), p)
    return p


def main():
    t0 = time.time()
    cell = float(sys.argv[sys.argv.index("--cell") + 1]) if "--cell" in sys.argv else 0.9
    skin, jeans, shoe, arm = shape.build()
    f = shape.FLOOR
    head = "--head" in sys.argv
    if head:
        value, lo = real.grid_of(skin, (-8.5 * cell, f - 178, -48), (46, f - 48, 58), cell)
    else:
        value, lo = real.grid_of(lambda p: np.minimum(np.minimum(skin(p), jeans(p)), shoe(p)), (-8.5 * cell, -3, -62), (258, f - 48, 76), cell)
    p, q = real.nets(value, lo, cell)
    # the half at x > 0, its rim on the middle, and its mirror image
    q = q[(p[q][:, :, 0] > -1e-6).all(1)]
    used, q = np.unique(q, return_inverse=True)
    p, q = p[used], q.reshape(-1, 4)
    rim = p[:, 0] < cell * 0.75
    edge = np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)])
    key = lambda e: e.min(1) * len(p) + e.max(1)
    k, c = np.unique(key(edge), return_counts=True)
    open_ = np.isin(key(edge), k[c == 1])
    rim = np.zeros(len(p), bool)
    rim[edge[open_].ravel()] = True
    p[rim, 0] = 0
    other = np.arange(len(p))
    other[~rim] = np.arange((~rim).sum()) + len(p)
    q = np.concatenate([q, other[q][:, ::-1]])
    p = np.concatenate([p, p[~rim] * (-1, 1, 1)])
    p, t = real.unpinch(p, real.tris_of(q))
    if not head:
        n = real.vertex_normals(p, t)
        m = p * (1, 1, 1)
        m[:, 0] = np.abs(m[:, 0])
        limb = (arm(m) < 2.5) & (m[:, 1] < f - 170) & (m[:, 0] > 62) | (m[:, 0] > 92)
        p = smooth(p, t, limb & (m[:, 0] < 215), 12)
        p = p + n * relief(p, n, limb)[:, None]
        care, dense = shape.attention(p, limb)
        np.savez(OUT / "fine.npz", p=p, t=t, limb=limb, care=care, dense=dense, part=shape.parts(p))
    else:
        np.savez(OUT / "head.npz", p=p, t=t)
    print("points", len(p), "triangles", len(t), "open rim", int(open_.sum()), f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
