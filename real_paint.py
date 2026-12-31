"""Textures from the three views: python real_paint.py <id> [--hair] [--size 2048] -> out/<id>/skin.png, hair.png

Every texel asks each view that sees it for its colour. Broad tone is blended widely so that no edge shows
between views; fine detail comes from the view that looks at it straightest.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import real
from real_hair import MASS_SHARE, draw_lock, hair_mesh, lock_nodes, smear, strand_table, strand_ways
from real_views import OUT, Fine, Sight, cubic, look_up, looks, photo, shape, soft, spread, strands


class Views:
    def __init__(self, p, t, hair):
        self.photo = {k: photo(k) for k in (["hair", "body"] if hair else ["body", "limb", "cloth"])}
        self.sight, self.fine = Sight(p, t), []
        if hair:
            self.fine = [(v, Fine(b, 5, strands(b, shape.STRAND, n))) for n, (v, b) in enumerate(shape.HAIR_BOX.items())]
        else:
            self.fine = [("front", Fine(shape.FACE_BOX, 6, lambda xy, c, size: shape.drawn(xy, c, look_up(soft(), xy)), shape.features))]

    def colour(self, p, n, kind, limb):
        total, c, sure = [0, 0], [0, 0], 0
        hair = kind == "hair"
        hairy = 1.0 if hair else shape.hairy(p)
        for view, (xy, good, cos) in looks(p, n, limb, self.sight, hair).items():
            sharp, tone = self.photo[kind][view]
            blurred, fine = look_up(tone, xy), cubic(sharp, xy)
            for v, extra in self.fine:
                if v == view and kind in ("body", "hair"):
                    fine = fine + extra(xy)
            sure = np.maximum(sure, good)
            clear = np.clip((good - 0.28) / 0.25, 0, 1)[:, None] if hair else 1          # hair seen edge-on shows no strands
            left = 1e-7 * (0.02 + np.clip(cos + 1.05, 0, 2) ** 6) * (1.0001 - shape.hidden(view, xy, limb)) * (1 if hair else shape.faces(view, p))
            for band, power, colour in ((0, 1.3 + 1.7 * hairy, blurred), (1, 5 + 4 * hairy, (fine - blurred) * clear)):
                w = good ** power * (1 if hair else shape.trust(view, p, n, limb, band == 0) ** (1 - hairy)) + left
                c[band] = c[band] + w[:, None] * colour
                total[band] = total[band] + w
        return np.clip(c[0] / total[0][:, None] + c[1] / total[1][:, None], 0, 255), sure


def texels(uv, size):
    """Which texels are covered: (rows, columns, triangle, barycentric)."""
    xy = np.stack([uv[..., 0] * size, (1 - uv[..., 1]) * size], -1).reshape(-1, 2)
    corners = np.arange(len(uv) * 3).reshape(-1, 3)
    which, bary = np.full((size, size), -1), np.zeros((size, size, 3))

    def put(i, b, y, x):
        bary[y, x] = b
    real.raster(xy, np.zeros(len(xy)), corners, np.full((size, size), -np.inf), which, put)
    # slivers thinner than a texel: the texels they run through
    a, b, c = (xy[corners[:, i]] for i in range(3))
    side = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)], 1)
    high = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / np.maximum(side.max(1), 1e-9)
    for i in np.nonzero(high < 2.5)[0]:
        n = int(side[i].max() * 2) + 2
        k, u = side[i].argmax(), (np.arange(n) + 0.5) / n
        w = np.full((n, 3), 0.06)
        w[:, k], w[:, (k + 1) % 3] = (1 - u) * 0.94, u * 0.94
        q = np.clip(np.floor(w @ xy[corners[i]]).astype(int), 0, size - 1)
        free = which[q[:, 1], q[:, 0]] < 0
        which[q[free, 1], q[free, 0]], bary[q[free, 1], q[free, 0]] = i, w[free]
    y, x = np.nonzero(which >= 0)
    return y, x, which[y, x], bary[y, x]


def grow(img, known, times=2):
    """A few texels round every piece in its own colour, for the filtering at its edge."""
    for _ in range(times):
        total, count = np.zeros_like(img), np.zeros(known.shape, np.float32)
        for step in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            k = np.roll(known, step, (0, 1))
            total += np.roll(img, step, (0, 1)) * k[..., None]
            count += k
        new = ~known & (count > 0)
        img[new], known = total[new] / count[new, None], known | new
    return img, known


def main():
    t0 = time.time()
    size = int(sys.argv[sys.argv.index("--size") + 1]) if "--size" in sys.argv else 2048
    hair = "--hair" in sys.argv
    name = "hair" if hair else "skin"
    low = hair_mesh() if hair else np.load(OUT / "fine_low.npz")
    p, t = low["p"].astype(float), low["t"]
    n = real.vertex_normals(p, t)
    mass = ~low["lock"] if hair else np.ones(len(t), bool)          # the locks do not hide the mass: the picture lies on both
    views = Views(p, t[mass], hair)
    y, x, f, b = texels(low["uv"][mass], size)                              # (the mass comes first)
    print("texels used", f"{len(y) / size**2:.0%}", f"{time.time() - t0:.0f} s")
    at = np.einsum("ij,ijk->ik", b, p[t[f]])
    nn = np.einsum("ij,ijk->ik", b, n[t[f]])
    nn /= np.maximum(np.linalg.norm(nn, axis=1), 1e-9)[:, None]
    l = shape.is_limb(at) & (not hair)
    skin = l if hair else l | (shape.pit(at, nn, l) > 0.5) | shape.armpit(at)
    c, sure = np.empty((len(at), 3), np.float32), np.empty(len(at), np.float32)

    def work(s):
        c[s], sure[s] = views.colour(at[s], nn[s], "hair" if hair else "limb" if skin[s[0]] else "body", l[s])

    groups = [np.nonzero(skin == v)[0] for v in (False, True)]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(work, [a[i:i + 100000] for a in groups for i in range(0, len(a), 100000)]))
    if hair:                                                             # the top of the head, which no view shows: strands are drawn
        calm = 1 - np.clip((sure - 0.28) / 0.25, 0, 1)
        i = np.nonzero(calm > 0.02)[0]
        c[i] *= 1 + (smear(at[i], strand_ways()(at[i], nn[i])) * calm[i])[:, None]
        c *= shape.hair_shade(at, nn)[:, None]
        k = shape.cropped(at)                                            # its edge looks like the skin under it
        i = np.nonzero(k > 0.01)[0]
        c[i] += k[i, None] * (views.colour(at[i], nn[i], "body", l[i])[0] - c[i])
    else:
        c = shape.finish(c, at, nn, l, sure, skin)
        w, deep = shape.dressed(at, nn, l)
        i = np.nonzero(w > 0.01)[0]
        q, m, k = at[i], nn[i], l[i]
        a, b = (views.colour(q, m, kind, k)[0] for kind in ("limb", "cloth"))
        d, cloth = deep[i], np.clip(0.5 + deep[i] / 0.9, 0, 1)[:, None]
        a = a * (1 - 0.2 * np.exp(-(d / 0.8) ** 2) * (d < 0))[:, None]                      # the cloth's edge throws a thin shade
        c[i] += w[i, None] * (a * (1 - cloth) + b * cloth - c[i])
    img, known = np.zeros((size, size, 3), np.float32), np.zeros((size, size), bool)
    img[y, x], known[y, x] = c, True
    if hair:                                                             # a lock's colour comes from a few points, its strands are drawn
        see = np.zeros((size, size, 1), np.float32)                      # the mass is solid down to its ragged edge, and so is the paper round its pieces
        see[y, x, 0] = np.clip(0.5 + shape.rim(at) * 7, 0, 1)
        low_part = slice(int(size * (1 - MASS_SHARE)), size)
        see[low_part] = spread(*grow(see[low_part], known[low_part], 6))
        see = see[..., 0]
        q, m = lock_nodes(low["strips"])
        q, m = q.reshape(-1, 3), m.reshape(-1, 3)
        nodes = views.colour(q, m, "hair", np.zeros(len(q), bool))[0] * shape.hair_shade(q, m)[:, None]
        nodes = nodes.reshape(len(low["strips"]), -1, 5, 3).astype(np.float32)
        table = strand_table()

        def lock(i):
            a = draw_lock(i, nodes[i], low["wide"][i], low["long"][i], low["loose"][i], low["pale"][i], size * low["scale"], table)
            u, v = np.floor(low["at"][i]).astype(int)
            at = slice(v, v + len(a)), slice(u, u + a.shape[1])
            img[at], see[at], known[at] = a[..., :3], a[..., 3], a[..., 3] > 0.02

        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lock, range(len(nodes))))
    img = spread(*grow(img, known))
    if hair:
        img = np.concatenate([img, 64 + see[..., None] * 127], 2)          # cut at a half; never 0, for pictures lose their colour there
    real.save_png(OUT / f"{name}.png", np.clip(img + 0.5, 0, 255).astype(np.uint8))
    print(name, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
