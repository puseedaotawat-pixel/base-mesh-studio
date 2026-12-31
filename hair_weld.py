"""Closed bodies that run into each other made one closed skin: what lies inside of another one is cut away.

A place where the skins cross is named by what crosses there, an edge and a triangle or three triangles, so that all
the triangles around it find the same point; the points are moved by a hair's breadth first, so that no two things
just touch.
"""
from itertools import combinations

import numpy as np

import checks
from hair_plane import filling, turn
from hair_solid import edges, reduce

SHAKE = 2e-3            # how far the points are moved, in the units of the bodies (pixels); farther with every try


def crossings(x, t, part):
    """Where the edges of a body go through triangles of the others: {(edge, triangle): point}, the edges as pairs
    of points; and the triangles at each edge."""
    lo, hi = x[t].min(1), x[t].max(1)
    at = {}
    for i, tri in enumerate(t.tolist()):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            at.setdefault((min(a, b), max(a, b)), []).append(i)
    e, own = np.array(list(at)), {}
    a, b, who = x[e[:, 0]], x[e[:, 1]], part[t[:, 0]]
    el, eh, of = np.minimum(a, b), np.maximum(a, b), part[e[:, 0]]
    p0, p1, p2 = x[t].transpose(1, 0, 2)
    n = np.cross(p1 - p0, p2 - p0)
    for s in range(0, len(e), 400):
        k = slice(s, s + 400)
        near = (of[k, None] != who) & (el[k, None] < hi).all(2) & (eh[k, None] > lo).all(2)
        i, j = np.nonzero(near)
        i += s
        da, db = ((a[i] - p0[j]) * n[j]).sum(1), ((b[i] - p0[j]) * n[j]).sum(1)
        ok = da * db < 0
        i, j, da, db = i[ok], j[ok], da[ok], db[ok]
        d = b[i] - a[i]
        side = [(np.cross(p[j] - a[i], q[j] - a[i]) * d).sum(1) for p, q in ((p0, p1), (p1, p2), (p2, p0))]
        ok = (np.sign(side[0]) == np.sign(side[1])) & (np.sign(side[1]) == np.sign(side[2]))
        for i, j, r in zip(i[ok], j[ok], (da / (da - db))[ok]):
            own[tuple(e[i].tolist()), int(j)] = a[i] + (b[i] - a[i]) * r
    return own, at


def tangled(x, t):
    """Whether a body runs through itself."""
    t = np.asarray(t)
    e = np.unique(np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
    i, j = np.nonzero(~(e[:, None, :, None] == t[None, :, None, :]).any((2, 3)))
    a, d, p = x[e[i, 0]], x[e[i, 1]] - x[e[i, 0]], x[t[j]]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    apart = ((a - p[:, 0]) * n).sum(1) * ((a + d - p[:, 0]) * n).sum(1) < 0
    side = np.stack([(np.cross(p[:, k] - a, p[:, (k + 1) % 3] - a) * d).sum(1) for k in range(3)])
    return bool((apart & ((side > 0).all(0) | (side < 0).all(0))).any())


def cut(x, t, part):
    """All triangles, divided along the lines where they cross those of other bodies: the points, the triangles, the
    triangle each came from, and the edges that lie on such a line. None if the points were moved badly."""
    own, at = crossings(x, t, part)
    points, name = [tuple(p) for p in x], {}

    def number(key, p):
        if key not in name:
            name[key] = len(points)
            points.append(tuple(p))
        return name[key]

    on_edge, ends = {}, {}
    for (e, j), p in own.items():
        k = number((e, j), p)
        on_edge.setdefault(e, []).append(k)
        for i in at[e]:
            ends.setdefault((min(i, j), max(i, j)), []).append(k)
    lines = {}
    for (i, j), k in ends.items():
        if len(k) != 2:
            return None
        lines.setdefault(i, []).append((j, *k))
        lines.setdefault(j, []).append((i, *k))
    out, of, seam = [], [], set()
    P = lambda k: np.array([points[i] for i in k])
    for i, tri in enumerate(t.tolist()):
        around = [(tri[c], tri[(c + 1) % 3]) for c in range(3)]
        rim = []
        for a, b in around:
            mid = on_edge.get((min(a, b), max(a, b)), [])
            mid = [mid[k] for k in np.argsort(((P(mid) - x[a]) ** 2).sum(1))] if mid else []
            chain = [a, *mid, b]
            rim += list(zip(chain, chain[1:]))
        mine = lines.get(i, [])
        if not mine and len(rim) == 3:
            out.append(tri)
            of.append(i)
            continue
        o, u = x[tri[0]], x[tri[1]] - x[tri[0]]
        n = np.cross(u, x[tri[2]] - o)
        u, v = u / np.linalg.norm(u), np.cross(n, u)
        v /= np.linalg.norm(v)
        flat = lambda k: np.stack([(P(k) - o) @ u, (P(k) - o) @ v], 1)
        split = {k: [] for k in range(len(mine))}
        for (c, (j, a, b)), (d, (l, e, f)) in combinations(enumerate(mine), 2):
            if len({a, b, e, f}) < 4 or part[t[j][0]] == part[t[l][0]]:
                continue
            q = flat([a, b, e, f])
            if turn(q[0], q[1], q[2]) * turn(q[0], q[1], q[3]) < 0 and turn(q[2], q[3], q[0]) * turn(q[2], q[3], q[1]) < 0:
                r = turn(q[2], q[3], q[0])
                r = r / (r - turn(q[2], q[3], q[1]))
                k = number(tuple(sorted((i, j, l))), np.array(points[a]) * (1 - r) + np.array(points[b]) * r)
                split[c].append(k)
                split[d].append(k)
        more = []
        for c, (_, a, b) in enumerate(mine):
            mid = split[c]
            mid = [mid[k] for k in np.argsort(((P(mid) - np.array(points[a])) ** 2).sum(1))] if mid else []
            chain = [a, *mid, b]
            more += list(zip(chain, chain[1:]))
        used = sorted({k for e in rim + more for k in e})
        new = {k: c for c, k in enumerate(used)}
        q = flat(used)
        size = max(np.ptp(q, axis=0).max(), 1e-9)
        f, whole = filling(q / size * 100, [(new[a], new[b]) for a, b in rim], [(new[a], new[b]) for a, b in more])
        have = {frozenset((g[c], g[(c + 1) % 3])) for g in f.tolist() for c in range(3)}
        if not whole or any(frozenset((new[a], new[b])) not in have for a, b in more):
            return None
        out += [[used[c] for c in g] for g in f.tolist()]
        of += [i] * len(f)
        seam |= {(min(e), max(e)) for e in more}
    return np.array(points), np.array(out), np.array(of), seam


def patches(t, seam):
    """The number of the patch each triangle belongs to: patches meet at the edges in `seam`."""
    beside, root = {}, list(range(len(t)))

    def top(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for i, g in enumerate(t.tolist()):
        for a, b in ((g[0], g[1]), (g[1], g[2]), (g[2], g[0])):
            e = min(a, b), max(a, b)
            if e in seam:
                continue
            if e in beside:
                root[top(i)] = top(beside[e])
            else:
                beside[e] = i
    return np.unique([top(i) for i in range(len(t))], return_inverse=True)[1]


def within(q, x, t, part, own):
    """In how many of the other bodies each point q lies. own: the body that it is on."""
    way = np.array([.5426, .7031, .4596])
    a, b, c = x[t[:, 0]], x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]
    h = np.cross(way, c)
    d, out = (b * h).sum(1), np.zeros(len(q), int)
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    for i, p in enumerate(q):
        s = p - a
        u, r = (s * h).sum(1) / d, np.cross(s, b)
        v, far = (r @ way) / d, (c * r).sum(1) / d
        hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (far > 0) & (part[t[:, 0]] != own[i])
        out[i] = (np.bincount(part[t[hit, 0]], np.sign(d[hit]), part.max() + 1).round() != 0).sum()
    return out


def loose(x, t):
    """The number of the piece that each triangle belongs to."""
    root = np.arange(len(x))
    while True:
        m, new = root[t].min(1), root.copy()
        for c in range(3):
            np.minimum.at(new, t[:, c], m)
        new = new[new]
        if (new == root).all():
            return np.unique(root[t[:, 0]], return_inverse=True)[1]
        root = new


def bulk(x, t):
    """What the skin holds: negative for a hollow."""
    return (np.cross(x[t[:, 0]], x[t[:, 1]]) * x[t[:, 2]]).sum() / 6


def welded(parts, tries=12):
    """One skin of closed bodies, each (points, triangles): the points, the triangles, and for each of them the body
    and the triangle of it that it lies on. Hollows inside are filled."""
    first = np.cumsum([0] + [len(p) for p, _ in parts])
    x0 = np.concatenate([p for p, _ in parts]).astype(float)
    t = np.concatenate([np.asarray(f) + k for (_, f), k in zip(parts, first)])
    part = np.repeat(np.arange(len(parts)), [len(p) for p, _ in parts])
    number = np.concatenate([np.arange(len(f)) for _, f in parts])
    for seed in range(tries):
        x = x0 + np.random.default_rng(seed).uniform(-1, 1, x0.shape) * SHAKE * (1 + seed) ** 2
        got = cut(x, t, part)
        if got is None:
            continue
        p, f, of, seam = got
        patch = patches(f, seam)
        size = np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1)
        order = np.argsort(-size)
        rep = order[np.unique(patch[order], return_index=True)[1]]     # the largest triangle of every patch
        free = within(p[f[rep]].mean(1), x, t, part, part[t[of[rep], 0]]) == 0
        keep = free[patch]
        f, of = f[keep], of[keep]
        who = loose(p, f)
        solid = np.array([bulk(p, f[who == i]) for i in range(who.max() + 1)]) * np.sign(bulk(x, t)) > 0
        f, of = f[solid[who]], of[solid[who]]
        if any(checks.topology(f)[k] for k in ("open_edges", "crowded_edges", "inconsistent_edges", "pinched_vertices")):
            continue
        used, f = np.unique(f, return_inverse=True)
        return p[used], f.reshape(-1, 3), part[t[of, 0]], number[of]
    raise ValueError("the bodies do not join")


# ------------------------------------------------------------------ few triangles

def held(x, t, kind, much):
    """The borders between triangles of two kinds as quadrics (see hair_solid.quadrics), so that they keep their place."""
    key, i, j = edges(t, len(x))
    ok = kind[i] != kind[j]
    a, b = key[ok] // len(x), key[ok] % len(x)
    way = x[b] - x[a]
    normal = lambda f: np.cross(x[t[f, 1]] - x[t[f, 0]], x[t[f, 2]] - x[t[f, 0]])
    l = np.linalg.norm(way, axis=1)
    n = np.cross(way, normal(i[ok]) + normal(j[ok]))
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    h, w = np.concatenate([n, -(n * x[a]).sum(1, keepdims=True)], 1), much * l ** 2
    q = w[:, None] * np.stack([h[:, i] * h[:, j] for i in range(4) for j in range(i, 4)], 1)
    return np.stack([np.bincount(a, q[:, k], len(x)) + np.bincount(b, q[:, k], len(x)) for k in range(10)], 1)


def pinned(x, t, much, sharp=2.4):
    """The pointed ends (the angles there add up to less than `sharp`) as quadrics that hold them where they are."""
    a, angle = x[t], np.zeros(len(x))
    for c in range(3):
        u, v = a[:, (c + 1) % 3] - a[:, c], a[:, (c + 2) % 3] - a[:, c]
        cos = (u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
        np.add.at(angle, t[:, c], np.arccos(np.clip(cos, -1, 1)))
    w, one, none = much * (angle < sharp), np.ones(len(x)), np.zeros(len(x))
    return w[:, None] * np.stack([one, none, none, -x[:, 0], one, none, -x[:, 1], one, -x[:, 2], (x ** 2).sum(1)], 1)


def nearest(q, n, x, t, normals):
    """The triangle that lies nearest to each point q and looks the same way as n."""
    a, b, c = x[t].transpose(1, 0, 2)
    ab, ac, out = b - a, c - a, np.zeros(len(q), int)
    d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
    d = np.maximum(d00 * d11 - d01 * d01, 1e-12)
    for i, p in enumerate(q):
        s = p - a
        d20, d21 = (s * ab).sum(1), (s * ac).sum(1)
        v, w = np.clip((d11 * d20 - d01 * d21) / d, 0, 1), np.clip((d00 * d21 - d01 * d20) / d, 0, 1)
        k = np.maximum(v + w, 1)
        off = ((s - ab * (v / k)[:, None] - ac * (w / k)[:, None]) ** 2).sum(1)
        out[i] = (off + 16 * (1 - normals @ n[i])).argmin()
    return out


def facing(x, t):
    n = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def lighter(x, t, kind, target, seen=None, much=3., hold=400., own=None, line=1.):
    """The skin with few triangles, and the kind of each. seen: how much each triangle's place counts; much, hold: how
    firmly the borders between the kinds and the pointed ends keep their place; own, line: the body each triangle comes
    from, and how firmly the borders between bodies keep theirs."""
    more = held(x, t, kind, much) + pinned(x, t, hold) + (0 if own is None else held(x, t, own, line))
    p, f = reduce(x, t, target, np.ones(len(t)) if seen is None else seen, flip=.3, more=more)
    n, old, a = facing(p, f), facing(x, t), p[f]
    votes = np.stack([kind[nearest(a[:, 0] * i + a[:, 1] * j + a[:, 2] * k, n, x, t, old)]
                      for i, j, k in ((.34, .33, .33), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6))], 1)
    return p, f, np.array([np.bincount(v).argmax() for v in votes])


def whole(parts, body, tris, share=.7):
    """Locks, each (name, points as x, row, ahead, triangles, which are dark), as one closed skin: points, triangles,
    which of them are dark. body, tris: the bare figure; what lies inside of it hardly counts. share: how many of the
    triangles of the locks stay."""
    turn = np.array((1, -1, 1))
    x, t, part, number = welded([(p * turn, np.array(f)) for _, p, f, _ in parts])
    dark = np.array([bool(parts[a][3][b]) for a, b in zip(part, number)]).astype(int)
    both, of = np.concatenate([x, body * turn]), np.r_[np.zeros(len(x), int), np.ones(len(body), int)]
    middle = x[t].mean(1)
    hid = within(middle, both, np.concatenate([t * 0, tris + len(x)]), of, np.zeros(len(t), int)) > 0
    piece = loose(x, t)         # what hangs in the air by itself is a scrap
    size = np.bincount(piece)[piece]
    keep = size > .1 * size.max()
    used, f = np.unique(t[keep], return_inverse=True)
    want = int(share * sum(len(q) for _, _, q, _ in parts))
    x, t, dark = lighter(x[used], f.reshape(-1, 3), dark[keep], want, np.where(hid[keep], .02, 1.), own=part[keep])
    return x * turn, t, dark.astype(bool)
