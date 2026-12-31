"""The hair's mesh: python real_hair.py <id> -> out/<id>/hair.npz (the mass, to be reduced) and cards.npz.

As games build real hair: a closed mass that carries the picture, and locks on it, thin strips whose
picture is cut into strands (LowPoly Studio's Alpha Clip). They run the way the strands run in the
picture; round the outline they stand off as far as the picture shows loose tips.
"""
import time

import numpy as np

import real
from real_views import OUT, RIGHT, cubic, figure, gauss, grain, load, look_up, looks, shape

UP = np.array([0.0, 1, 0])
MASS_SHARE = 0.27                       # how much of the texture's height the mass gets
STEPS = 5                               # pieces along a lock
STRANDS = 13


def strand_ways():
    """way(points, normals): the strands' direction in space, along the surface."""
    fields = {v: (b, *grain(b)) for v, b in shape.HAIR_BOX.items()}

    def way(p, n):
        fall = shape.lock_way(p)
        total = fall * 0.10
        for view, (xy, good, cos) in looks(p, n, np.zeros(len(p), bool), None, True).items():
            box, c, s, sure = fields[view]
            at = xy - box[:2]
            within = ((at > 1) & (at < np.array(box[2:]) - box[:2] - 1)).all(1) & shape.hair_seen(view, xy[:, 0], xy[:, 1])
            a = np.arctan2(look_up(s, at), look_up(c, at)) / 2
            d = np.cos(a)[:, None] * RIGHT[view] - np.sin(a)[:, None] * UP
            d = d * np.where((d * fall).sum(1) < 0, -1, 1)[:, None]
            total = total + d * (good ** 3 * within * look_up(sure, at))[:, None]
        total = total - n * (total * n).sum(1)[:, None]
        return total / np.maximum(np.linalg.norm(total, axis=1), 1e-9)[:, None]
    return way


def locks(full, seed=4):
    """Strips lying on the hair: points (locks, steps + 1, 2, 3), widths, lengths and how far each stands off (0..1)."""
    L, rng = shape.LOCKS, np.random.default_rng(seed)
    v = rng.normal(size=(9000, 3))
    p = np.array([0, shape.FLOOR - 82, 4]) + v / np.linalg.norm(v, axis=1)[:, None] * 54
    p = real.settle(full, p, 30, 4.0)
    room, loose = shape.lock_room(p)
    p = p[(np.abs(full(p)) < 0.3) & (room > 4) & (loose > 0)]
    keep = []
    for i in range(len(p)):
        if len(keep) < L["count"] and all(np.linalg.norm(p[i] - p[j]) > L["apart"] for j in keep):
            keep.append(i)
    p, way = p[keep], strand_ways()
    room, loose = shape.lock_room(p)
    m = len(p)
    long = rng.uniform(*L["long"], m) * (0.75 + 0.25 * loose)
    wide = rng.uniform(*L["wide"], m)
    lift = np.where(rng.random(m) < 0.5, rng.uniform(0, 0.04, m), rng.uniform(0.04, 0.17, m) * loose)          # (seen from below a lock is dark: none stands far off)
    past = rng.uniform(-1, 4, m)                            # how far below the hair's edge a lock may hang

    def lay(long):
        q, rows, before, reach = p, [], None, np.ones(m)
        for s in range(STEPS + 1):
            n = real.normals(full, q)
            d = way(q, n)
            if before is not None:
                d = d + before * 1.2                        # no sharp turns
                d -= n * (d * n).sum(1)[:, None]
                d /= np.linalg.norm(d, axis=1)[:, None]
            out = -0.4 + 0.9 * min(s / 1.5, 1) * (1 - 0.35 * shape.beside(q)) + lift * long * (s / STEPS) ** 1.7 * (1 - 0.7 * shape.beside(q))
            c, side = q + n * out[:, None], np.cross(d, n) * wide[:, None]
            rows.append(np.stack([c - side, c + side], 1))
            low = shape.lock_room(q)[0] + past
            reach = np.where((low < 0) & (reach == 1), max(s - 0.5, 1) / STEPS, reach)
            before = d
            q = real.settle(full, q + d * (long / STEPS)[:, None], 3, 2.0)
        return np.stack(rows, 1), reach
    long = np.maximum(long * lay(long)[1], 7)
    strips = lay(long)[0]
    a, b, c, d = strips[:, :-1, 0], strips[:, :-1, 1], strips[:, 1:, 0], strips[:, 1:, 1]
    face = np.cross(b - a, c - a) + np.cross(d - b, c - b)
    face /= np.maximum(np.linalg.norm(face, axis=2), 1e-9)[:, :, None]
    hull = real.normals(full, ((a + d) / 2).reshape(-1, 3)).reshape(face.shape)
    flat = np.abs((face * hull).sum(2)).min(1) > 0.35                          # no lock may turn on its side
    return strips[flat], wide[flat], long[flat], (np.clip(lift / 0.15, 0, 1) * 0.6)[flat]


def tips(seed=7):
    """The soft edge: short thin strips on the outline of the front and side picture, as far as hair shows there. Two
    each, leaning together like a roof, so that both sides of the head see them in the light."""
    rng, (fg, alpha) = np.random.default_rng(seed), figure()
    strips, wide, long = [], [], []
    for view, line in shape.outlines().items():
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        q = np.arange(1, s[-1], 2.2)
        c = real.blur(np.stack([np.interp(q, s, line[:, i]) for i in (0, 1)], 1), 1.0, 0)
        along = np.gradient(c, axis=0)
        along /= np.linalg.norm(along, axis=1)[:, None]
        out = np.stack([-along[:, 1], along[:, 0]], 1)
        crown = np.interp(0, c[:, 0] - shape.WHORL[2 if view == "side" else 0], np.arange(len(c)))
        fall = along * np.sign(np.arange(len(c)) - crown)[:, None]            # down both sides from the whorl
        t, room = np.arange(0, 14, 0.25), shape.tip_room(view, c)
        for i in range(len(c)):
            at = c[i] + out[i] * t[:, None]
            seen = cubic(alpha, shape.picture(view, shape.stand(view, at[:, 0], at[:, 1], 0 * t), np.zeros(len(t), bool))) > 0.32
            far = min(t[np.argmin(seen)] if not seen.all() else 0, room[i])
            if far < 0.5:
                continue
            d = out[i] * rng.uniform(0.5, 0.9) + fall[i] * rng.uniform(0.8, 1.2)
            d /= np.linalg.norm(d)
            L, w = rng.uniform(8, 13), rng.uniform(0.9, 1.6)
            u = np.linspace(1, 0, STEPS + 1)[:, None]
            path = c[i] + out[i] * (far + rng.uniform(-1.2, 0.6)) - d * L * u + out[i] * 1.5 * u * (1 - u)
            ridge = shape.stand(view, path[:, 0], path[:, 1], np.full(STEPS + 1, rng.uniform(-8, 8)))
            eye, off = (np.array([0.0, 0, 1]), np.array([out[i, 0], out[i, 1], 0])) if view == "front" else (np.array([-1.0, 0, 0]), np.array([0, out[i, 1], out[i, 0]]))
            over = np.cross(np.gradient(ridge, axis=0), eye)
            over *= (np.sign(over @ off + 1e-9) / np.linalg.norm(over, axis=1))[:, None]                     # square to the strip, away from the head
            for s in (1, -1):
                a = rng.uniform(0.25, 0.45)
                strips.append(np.stack([ridge, ridge + (eye * s * np.sin(a) - over * np.cos(a)) * 2 * w], 1))
                wide.append(w)
                long.append(L)
    return np.array(strips), np.array(wide), np.array(long), np.ones(len(long))


def tufts(seed=11):
    """The tufts that stand out in the picture: strips hanging down both sides of a common ridge, like roofs of
    different slope, so that the ridge is the crisp upper edge the picture shows and either side is in the light."""
    rng, strips, wide, long = np.random.default_rng(seed), [], [], []
    for *line, half in shape.TUFTS:
        for slope in ((0.9,) if half <= 1.2 else (0.3, 0.7, 1.05, 1.3)):
            u = np.linspace(rng.uniform(0, 0.15), rng.uniform(0.94, 1.04), STEPS + 1)
            ridge, over, aside = shape.tuft_line(line, u)
            for s in (1, -1):
                w = max(half * rng.uniform(0.55, 0.7), 0.7)
                a = slope + rng.uniform(-0.12, 0.12)
                strips.append(np.stack([ridge, ridge + (aside * s * np.cos(a) - over * np.sin(a)) * 2 * w * (1.1 - 0.5 * u[:, None])], 1))
                wide.append(w)
                long.append(np.linalg.norm(np.diff(ridge, axis=0), axis=1).sum())
    return np.array(strips), np.array(wide), np.array(long), np.full(len(long), 0.95)


def pack(sizes, tall, gap=4, size=2048):
    """Boxes (width, height in picture pixels) into shelves above the mass: texels per pixel, places of their corners (texels)."""
    order = np.argsort(-sizes[:, 1])
    for k in np.arange(12, 2, -0.1):
        x, y, high, places = 0, 0, 0, np.zeros((len(sizes), 2))
        for i in order:
            w, h = sizes[i] * k + gap
            if x + w > size:
                x, y, high = 0, y + high, 0
            places[i] = x + gap / 2, y + gap / 2
            x, high = x + w, max(high, h)
        if y + high < (1 - tall) * size - gap and (sizes[:, 0] * k + gap < size).all():
            return k, places
    raise SystemExit("the locks do not fit")


def cards():
    """All locks with their places in the texture."""
    _, full = shape.hair()
    strips, wide, long, loose = (np.concatenate(v) for v in zip(locks(full), tips(), tufts()))
    k, at = pack(np.stack([2 * wide, long], 1), MASS_SHARE)
    m, n = len(strips), STEPS + 1
    one = np.concatenate([[(2 * i, 2 * i + 1, 2 * i + 3), (2 * i, 2 * i + 3, 2 * i + 2)] for i in range(STEPS)])
    t = (one[None] + np.arange(m)[:, None, None] * 2 * n).reshape(-1, 3)
    place = np.stack([np.tile([0.0, 1.0], (m, n)) * 2 * wide[:, None], np.repeat(np.arange(n) / STEPS, 2)[None] * long[:, None]], 2) * k + at[:, None]
    uv = np.stack([place[..., 0], 2048 - place[..., 1]], 2).reshape(-1, 2)[t] / 2048
    p = strips.reshape(-1, 3)
    a, b, c = p[t].transpose(1, 0, 2)
    away = np.einsum("ij,ij->i", np.cross(b - a, c - a), (a + b + c) / 3 - (0, shape.FLOOR - 86, 2)).reshape(m, -1).sum(1) < 0
    turn = np.repeat(away, len(one))                        # a lock's face looks away from the head
    t[turn], uv[turn] = t[turn][:, ::-1], uv[turn][:, ::-1]
    pale = loose * np.clip((74 - shape.FLOOR + strips[:, -1, :, 1].mean(1)) / 14, 0.2, 1)              # how much its end catches the light
    return dict(p=p, t=t, uv=uv, wide=wide, long=long, loose=loose, pale=pale, at=at, scale=k / 2048)


def hair_mesh():
    """The reduced mass and the locks as one mesh; `lock`: which triangles belong to a lock."""
    a, b = np.load(OUT / "hair_low.npz"), np.load(OUT / "cards.npz")
    return dict(p=np.concatenate([a["p"], b["p"]]), t=np.concatenate([a["t"], b["t"] + len(a["p"])]), uv=np.concatenate([a["uv"], b["uv"]]),
                lock=np.arange(len(a["t"]) + len(b["t"])) >= len(a["t"]), strips=b["p"].reshape(-1, STEPS + 1, 2, 3),
                wide=b["wide"], long=b["long"], loose=b["loose"], pale=b["pale"], at=b["at"], scale=float(b["scale"]))


# ---------------------------------------------------------------- the picture

def smear(p, way, seed=3):
    """Light and dark drawn out along the strands, for where no view shows any."""
    rng, out = np.random.default_rng(seed), 0
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]                                          # the grid must not show
    p, way = p @ turn, way @ turn
    for cell, reach, part in ((0.4, 6, 0.085), (1.7, 13, 0.075)):
        noise, total = rng.random((64, 64, 64)).astype(np.float32), 0
        for s in np.arange(-reach, reach, cell * 0.93):
            i = np.floor((p + way * s) / cell).astype(int) & 63
            total = total + noise[i[:, 0], i[:, 1], i[:, 2]]
        out = out + part * np.clip((total - total.mean()) / total.std(), -2, 2)
    return out


def strand_table():
    rng = np.random.default_rng(9)
    n, L = 1200, shape.LOCKS
    u = lambda lo, hi: rng.uniform(lo, hi, (n, STRANDS))
    place = (np.arange(STRANDS) + 0.5) / STRANDS * 2 - 1 + u(-0.09, 0.09)
    return dict(place=np.clip(place, -0.96, 0.96) * 0.9, meet=np.repeat(rng.uniform(0.25, 0.8, (n, 1)), STRANDS, 1), to=np.repeat(rng.uniform(-0.45, 0.45, (n, 1)), STRANDS, 1),
                start=u(0, 0.3), end=u(0.6, 1.0), thick=u(0.24, 0.5), tone=np.clip(rng.normal(size=(n, STRANDS)), -1.8, 1.8), wave=u(0, 6.28), swing=u(0.05, 0.28))


def lock_nodes(strips, across=5, along=33):
    """Points spread over every lock (locks x along x across, 3) and their normals: where its colour is asked."""
    v = np.linspace(0, STEPS, along)
    i = np.minimum(v.astype(int), STEPS - 1)
    f, u = (v - i)[None, :, None, None], np.linspace(0, 1, across)[None, None, :, None]
    side = strips[:, i] * (1 - f) + strips[:, i + 1] * f                       # locks, along, 2, 3
    p = side[:, :, :1] * (1 - u) + side[:, :, 1:] * u
    n = np.cross(side[:, :, 1] - side[:, :, 0], np.gradient(side.mean(2), axis=1))
    n /= np.maximum(np.linalg.norm(n, axis=2), 1e-9)[:, :, None]
    off = p.mean(2) - (0, shape.FLOOR - 86, 2)
    n *= np.sign((off * n).sum((1, 2)))[:, None, None]
    off = off / np.linalg.norm(off, axis=2)[:, :, None]
    n = n + off * np.clip((np.abs(p[..., 0].mean(2)) - 22) / 8, 0, 1)[:, :, None]                 # beside the head front and side picture share the colour
    n /= np.linalg.norm(n, axis=2)[:, :, None]
    return p, np.repeat(n[:, :, None], across, 2)


def draw_lock(i, nodes, wide, long, loose, pale, texels, table):
    """One lock's picture (rows x columns x 4, the last how solid): colours from its nodes, strands from the table."""
    T = {k: v[i].astype(np.float32) for k, v in table.items()}
    h, w = int(np.ceil(long * texels)), int(np.ceil(2 * wide * texels))
    v, x = ((np.arange(h) + 0.5) / (long * texels)).astype(np.float32), ((np.arange(w) + 0.5) / texels - wide).astype(np.float32)
    a, b = nodes.shape[:2]
    y, u = np.clip(v * (a - 1), 0, a - 1.001), np.clip((x / wide + 1) / 2 * (b - 1), 0, b - 1.001)
    j, k = y.astype(int), u.astype(int)
    f, g = (y - j)[:, None, None], (u - k)[None, :, None]
    rows = nodes[j] * (1 - f) + nodes[j + 1] * f
    colour = rows[:, k] * (1 - g) + rows[:, k + 1] * g
    dark = np.clip((186 - colour.mean(-1, keepdims=True)) / 45, 0, 1) * 0.6 * pale * np.clip(v * 1.4, 0, 1)[:, None, None]
    colour = colour * (1 - dark) + np.array(shape.TIP, np.float32) * dark
    v = v[:, None]
    meet = T["meet"] if loose < 0.99 else 0.72 + 0.28 * T["meet"]
    to = T["to"] if loose < 0.9 else 0.4 * T["to"] - 0.65                                         # loose ends run to a point on their ridge
    c = T["place"] * wide * (1 - meet * v ** 1.6) + to * wide * meet * v ** 1.6 + T["swing"] * np.sin(T["wave"] + v * 5)
    s = (v - T["start"]) / (T["end"] - T["start"])
    half = np.where((s > 0) & (s < 1), T["thick"] * np.clip(s / 0.12, 0, 1) * np.clip(1 - s, 0, 1) ** 0.55, -9)[:, None]      # rows, 1, strands
    deep = half - np.abs(x[None, :, None] - c[:, None])
    top = deep.argmax(2)
    d = np.take_along_axis(deep, top[..., None], 2)[..., 0]
    hw = np.take_along_axis(np.broadcast_to(half, deep.shape), top[..., None], 2)[..., 0]
    off = np.clip((hw - d) / np.maximum(hw, 0.05), 0, 1)
    light = 1.045 + 0.07 * T["tone"][top] - 0.13 * off ** 2 - 0.12 * np.clip(1 - v / 0.3, 0, 1)
    return np.concatenate([colour * light[..., None], np.clip(0.5 + d * texels, 0, 1)[..., None]], 2)


def main():
    t0 = time.time()
    mass, _ = shape.hair()
    f, cell = shape.FLOOR, 0.8
    value, lo = real.grid_of(mass, (-46, f - 146, -50), (46, f - 38, 58), cell)
    p, q = real.nets(value, lo, cell)
    p, t = real.unpinch(p, real.tris_of(q))
    a = load().mean(-1)
    waves = np.clip(gauss(a, 1.3) - gauss(a, 5.0), -30, 25)
    n = real.vertex_normals(p, t)
    total, out = 1e-6, 0
    for view, (xy, good, cos) in looks(p, n, np.zeros(len(p), bool), None, True).items():
        w = good ** 2 * shape.hair_seen(view, xy[:, 0], xy[:, 1])
        out, total = out + w * look_up(waves, xy), total + w
    calm = np.clip((shape.mass_edge(p) - (f - p[:, 1])) / 12, 0, 1)
    p = p + n * (out / total * 0.05 * np.clip(total * 3, 0, 1) * calm)[:, None]
    np.savez(OUT / "hair.npz", p=p, t=t, care=np.full(len(p), 0.5), dense=np.ones(len(p)), tall=MASS_SHARE)
    c = cards()
    np.savez(OUT / "cards.npz", **c)
    print("mass", len(t), "locks", len(c["wide"]), "of", len(c["t"]), "triangles,", f"{c['scale'] * 2048:.1f} texels a pixel,", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
