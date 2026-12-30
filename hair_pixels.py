"""Masks and pictures of the hair: spots, distances, lines, and what a line of sight meets first. Pictures
are arrays of rows from the top; a mask is a picture of True and False; lengths are in pixels."""
import numpy as np

from sheet import feature, opened, soft


def labels(on):
    """The spots of a mask that hang together (by their sides), numbered from 1: runs of its lines, joined where
    they touch."""
    h, w = on.shape
    p = np.zeros((h, w + 1), np.int8)
    p[:, :-1] = on
    d = np.diff(np.concatenate([np.zeros((h, 1), np.int8), p], 1), axis=1)
    y, a = np.nonzero(d == 1)
    b = np.nonzero(d == -1)[1]
    n = len(y)
    if not n:
        return np.zeros((h, w), int)
    # Runs of neighbouring lines that share a column are found with a sorted key
    key = y.astype(np.int64) * (w + 2)
    lo = np.searchsorted(key + b, key + (w + 2) + a, "right")
    hi = np.searchsorted(key + a, key + (w + 2) + b, "left")
    k = np.maximum(hi - lo, 0)
    i = np.repeat(np.arange(n), k)
    j = np.repeat(lo, k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k))
    root = np.arange(n)
    while True:
        ri, rj = root[i], root[j]
        m = np.minimum(ri, rj)
        new = root.copy()
        np.minimum.at(new, ri, m)
        np.minimum.at(new, rj, m)
        while (new[new] != new).any():
            new = new[new]
        if (new == root).all():
            break
        root = new
    u, num = np.unique(root, return_inverse=True)
    out = np.zeros(h * (w + 1) + 1, np.int64)
    np.add.at(out, y * (w + 1) + a, num + 1)
    np.add.at(out, y * (w + 1) + b, -(num + 1))
    return np.cumsum(out)[:-1].reshape(h, w + 1)[:, :w]


def joined(m, seed):
    """The spots of m that contain something of seed."""
    lab = labels(m)
    keep = np.zeros(lab.max() + 1, bool)
    keep[lab[seed & m]] = True
    keep[0] = False
    return keep[lab]


def drop(m, size):
    """The spots of m with at least `size` pixels."""
    lab = labels(m)
    n = np.bincount(lab.ravel())
    n[0] = 0
    return (n >= size)[lab]


def away(m, reach):
    """How far every pixel of m lies from the nearest one that is not, up to `reach` pixels; 0 outside m."""
    h, w = m.shape
    far = float(reach + 1)
    r = int(reach) + 1
    out = np.where(m, far, 0.)
    # Nothing happens far from where m is on, and far from where it is off
    box = 0, h, 0, w
    for q, more in ((m, 1), (~m, r + 1)):
        ys, xs = np.nonzero(q.any(1))[0], np.nonzero(q.any(0))[0]
        if not len(ys):
            return out
        box = (max(box[0], ys[0] - more), min(box[1], ys[-1] + 1 + more), max(box[2], xs[0] - more),
               min(box[3], xs[-1] + 1 + more))
    if box[0] >= box[1] or box[2] >= box[3]:
        return out
    s = np.s_[box[0]:box[1], box[2]:box[3]]
    g = out[s].astype(np.float32)
    for y in range(1, len(g)):
        np.minimum(g[y], g[y - 1] + 1, out=g[y])
    for y in range(len(g) - 2, -1, -1):
        np.minimum(g[y], g[y + 1] + 1, out=g[y])
    g *= g
    o = g.copy()
    wide = g.shape[1]
    for d in range(1, min(r + 1, wide)):
        q = g + np.float32(d * d)
        np.minimum(o[:, d:], q[:, :-d], out=o[:, d:])
        np.minimum(o[:, :-d], q[:, d:], out=o[:, :-d])
    out[s] = np.minimum(np.sqrt(o), far)
    return out


def signed(m, reach):
    """The distance to the edge of m: positive inside, negative outside, no farther than `reach`."""
    return away(m, reach) - away(~m, reach)


def grown(m, r):
    """m and all that is within r pixels of it."""
    return away(~m, int(r) + 2) <= r


def without_holes(m):
    """m with its holes filled."""
    lab = labels(~m)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return ~np.isin(lab, edge[edge > 0])


def bilinear(a, y, x):
    """What a picture (or several in one) shows between its pixels; y, x: in pixels, whole numbers are their
    middles."""
    h, w = a.shape[:2]
    y, x = np.clip(y, 0, h - 1.001), np.clip(x, 0, w - 1.001)
    i, j = y.astype(int), x.astype(int)
    f, g = y - i, x - j
    if a.ndim > 2:
        f, g = f[..., None], g[..., None]
    return (a[i, j] * (1 - g) + a[i, j + 1] * g) * (1 - f) + (a[i + 1, j] * (1 - g) + a[i + 1, j + 1] * g) * f


def slid(a, r, f):
    """The largest or the smallest number (f: np.max, np.min) in a square round every pixel."""
    for axis in (0, 1):
        a = f(np.lib.stride_tricks.sliding_window_view(np.pad(a, [(r, r) if i == axis else (0, 0) for i in (0, 1)],
                                                              "edge"), 2 * r + 1, axis=axis), axis=-1)
    return a


def nearest_surface(u, v, w, tris, shape, which=False):
    """What a view of triangles sees: for every pixel the largest w of a surface given by its corners, u the column
    and v the row; -inf where there is none. which: the number of the triangle as well, -1 where there is none."""
    out, num = np.full(shape, -np.inf), np.full(shape, -1)
    x, y, z = u[tris], v[tris], w[tris]
    d = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    lo = np.maximum(np.stack([x.min(1), y.min(1)], 1), 0).astype(int)
    hi = np.minimum(np.stack([x.max(1), y.max(1)], 1).astype(int) + 2, shape[::-1])
    for i in np.nonzero((np.abs(d) > 1e-9) & (lo < hi).all(1))[0]:
        (u0, v0), (u1, v1), (x0, x1, x2), (y0, y1, y2) = lo[i], hi[i], x[i], y[i]
        gx, gy = np.arange(u0, u1) + .5 - x0, (np.arange(v0, v1) + .5 - y0)[:, None]
        l1 = (gx * (y2 - y0) - (x2 - x0) * gy) / d[i]
        l2 = ((x1 - x0) * gy - gx * (y1 - y0)) / d[i]
        l0 = 1 - l1 - l2
        near, box = l0 * z[i, 0] + l1 * z[i, 1] + l2 * z[i, 2], (slice(v0, v1), slice(u0, u1))
        on = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & (near > out[box])
        out[box][on] = near[on]
        num[box][on] = i
    return (out, num) if which else out


def nearest_of(source, want):
    """For the pixels wanted: the number of the nearest pixel of source (none farther than 60)."""
    out = np.arange(source.size).reshape(source.shape)
    ys, xs = np.nonzero(source & grown(want, 60))
    wy, wx = np.nonzero(want)
    for i in range(0, len(wy), 400):
        d = (wy[i:i + 400, None] - ys) ** 2 + (wx[i:i + 400, None] - xs) ** 2
        j = d.argmin(1)
        out[wy[i:i + 400], wx[i:i + 400]] = ys[j] * source.shape[1] + xs[j]
    return out


def filled_depth(d):
    """A picture of depths without gaps: the nearest number along the row, then along the column."""
    d = np.where(np.isfinite(d), d, np.nan)
    for axis in (1, 0):
        q = np.moveaxis(d, axis, 1)
        n = q.shape[1]
        at = np.arange(n)
        f = np.where(np.isfinite(q), at, -10 ** 6)
        left = np.maximum.accumulate(f, 1)
        g = np.where(np.isfinite(q), at, 10 ** 6)
        right = np.minimum.accumulate(g[:, ::-1], 1)[:, ::-1]
        use = np.where(at - left <= right - at, left, right)
        ok = (use >= 0) & (use < n)
        q[:] = np.where(ok, np.take_along_axis(q, np.clip(use, 0, n - 1), 1), np.nan)
    return np.where(np.isfinite(d), d, -9e3)


def tone(a, c, where):
    """How far the colours of the pixels `where` lie from the nearest of the colours c (sheet.feature); 9
    elsewhere."""
    f = feature(soft(a, .7)[where]).astype(np.float32)
    c = np.asarray(c, np.float32)
    out = np.full(a.shape[:2], 9.)
    best = np.full(len(f), 81., np.float32)
    for q in c:
        np.minimum(best, ((f - q) ** 2).sum(-1), out=best)
    out[where] = np.sqrt(best)
    return out


def cut(c, wx, wy, x, y, turns):
    """The set of pixels with the least sum of c inside it plus the weights wx, wy of the edges round it, by the
    steps of Chambolle and Pock. x, y: where to start, as given back the last time."""
    d = np.zeros_like(c)
    d[:, 1:] += wx
    d[:, :-1] += wx
    d[1:] += wy
    d[:-1] += wy
    t = 2 / np.maximum(d, 1e-3)
    a, b = y
    e = x.copy()
    for _ in range(turns):
        np.clip(a + .25 * (e[:, 1:] - e[:, :-1]), -1, 1, out=a)
        np.clip(b + .25 * (e[1:] - e[:-1]), -1, 1, out=b)
        p, q = a * wx, b * wy
        g = c.copy()
        g[:, 1:] += p
        g[:, :-1] -= p
        g[1:] += q
        g[:-1] -= q
        new = np.clip(x - t * g, 0, 1)
        e = 2 * new - x
        x = new
    return x, (a, b)


def pool(smp, ws=None):
    """Samples of colours (colours, how many of each) as one, all of the same weight or of the weights ws."""
    ws = ws or [1.] * len(smp)
    return (np.concatenate([q[0] for q in smp]),
            np.concatenate([q[1] / max(q[1].sum(), 1e-9) * w for q, w in zip(smp, ws)]))


def near(f, c, dark=1.):
    """How far each of the colours f lies from the nearest of the colours c; what is darker counts `dark` times."""
    if not len(c):
        return np.full(len(f), 9.)
    d = f[:, None] - np.asarray(c)[None]
    d[..., 2] *= np.where(d[..., 2] < 0, dark, 1)
    return np.sqrt((d ** 2).sum(-1).min(1))


def spread_out(F, seed, ok, most):
    """Seed, and what of ok can be reached from it by steps of colour (F) smaller than `most`: a graph of pixels,
    done with spots on a doubled grid."""
    h, w = ok.shape
    g = np.zeros((2 * h - 1, 2 * w - 1), bool)
    g[::2, ::2] = ok
    g[::2, 1::2] = ok[:, 1:] & ok[:, :-1] & (((F[:, 1:] - F[:, :-1]) ** 2).sum(-1) < most ** 2)
    g[1::2, ::2] = ok[1:] & ok[:-1] & (((F[1:] - F[:-1]) ** 2).sum(-1) < most ** 2)
    s = np.zeros_like(g)
    s[::2, ::2] = seed
    return joined(g, s)[::2, ::2]


def kmeans(f, k, w=None, seed=0, n=12):
    """Colours f of the weights w in k groups: their middles, their shares, and the group of every colour."""
    r = np.random.default_rng(seed)
    k = min(k, len(f))
    w = np.ones(len(f)) if w is None else w
    c = f[r.choice(len(f), 1, p=w / w.sum())]
    for _ in range(k - 1):
        d = ((f[:, None] - c[None]) ** 2).sum(-1).min(1) * w
        c = np.concatenate([c, f[r.choice(len(f), 1, p=d / max(d.sum(), 1e-12))]]) if d.sum() > 0 else c
    k = len(c)
    for _ in range(n):
        l = ((f[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        s = np.bincount(l, w, minlength=k)
        c = np.stack([np.bincount(l, w * f[:, j], minlength=k) for j in range(3)], 1) / np.maximum(s, 1e-9)[:, None]
    return c[s > 0], s[s > 0] / w.sum(), l


def simple(q, tol):
    """The points of an open line that keep it within tol (Douglas and Peucker), as numbers. tol: one number or one
    for each point."""
    keep = {0, len(q) - 1}
    todo = [(0, len(q) - 1)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        d = q[j] - q[i]
        l = np.linalg.norm(d)
        v = q[i + 1:j] - q[i]
        w = (np.linalg.norm(v - (v @ d)[:, None] * d / max(l * l, 1e-12), axis=1) if l > 1e-9
             else np.linalg.norm(v, axis=1))
        k = int(w.argmax())
        if w[k] > (tol[i + 1 + k] if np.ndim(tol) else tol):
            k += i + 1
            keep.add(k)
            todo += [(i, k), (k, j)]
    return sorted(keep)


def borders(lab):
    """The lines between spots of different numbers (-1: outside), from meeting point to meeting point: lists of
    the corners of pixels (row, column), and the numbers on both sides."""
    L = np.pad(lab, 1, constant_values=-1)
    h, w = L.shape
    links = {}
    down = np.argwhere(L[:, 1:] != L[:, :-1])
    across = np.argwhere(L[1:] != L[:-1])
    # The corner (y, x) is the upper left one of the pixel (y, x) of L
    for y, x in down.tolist():
        a, b = (y, x + 1), (y + 1, x + 1)
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)
    for y, x in across.tolist():
        a, b = (y + 1, x), (y + 1, x + 1)
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)
    node = {a for a, l in links.items() if len(l) != 2}
    out = []
    used = set()

    def sides(a, b):
        (y0, x0), (y1, x1) = sorted((a, b))
        return (int(L[y0, x0 - 1]), int(L[y0, x0])) if x0 == x1 else (int(L[y0 - 1, x0]), int(L[y0, x0]))

    def walk(a, b):
        line = [a, b]
        used.add(frozenset((a, b)))
        while line[-1] not in node and line[-1] != line[0]:
            c = next(q for q in links[line[-1]] if q != line[-2])
            used.add(frozenset((line[-1], c)))
            line.append(c)
        return line

    for a in sorted(node):
        for b in links[a]:
            if frozenset((a, b)) not in used:
                l = walk(a, b)
                out.append((np.array(l) - 1, sides(l[0], l[1])))
    for a in sorted(links):
        if a not in node:
            for b in links[a]:
                if frozenset((a, b)) not in used:
                    l = walk(a, b)
                    out.append((np.array(l) - 1, sides(l[0], l[1])))
    return out


def trimmed(m, r, keep):
    """m without the small teeth and notches of its outline (narrower than 2 r); those longer than `keep` stay: the
    points of locks and the gaps between them."""
    for fill in (False, True):
        a = ~m if fill else m
        o = opened(a, r)
        d = a & ~o
        lab = labels(d)
        if not lab.any():
            continue
        far = away(~o, 2 * keep + 2)
        top = np.zeros(lab.max() + 1)
        np.maximum.at(top, lab.ravel(), far.ravel())
        a = o | d & (top[lab] > keep)
        m = ~a if fill else a
    return m


def spots(m, T, wide, tall, area, start, least, most):
    """Neighbouring pixels of m of much the same T made one spot, the most alike first (Mumford and Shah). wide,
    tall: the lengths of a pixel's upper and left side; start: how unlike they may be; least: the smallest area
    of a spot; most: the number of spots. Gives the number of every pixel's spot."""
    num = np.full(m.shape, -1)
    num[m] = np.arange(m.sum())
    e1 = m[:, 1:] & m[:, :-1]
    e2 = m[1:] & m[:-1]
    r = np.concatenate([num[:, :-1][e1], num[:-1][e2]])
    s = np.concatenate([num[:, 1:][e1], num[1:][e2]])
    L = np.concatenate([tall[:, 1:][e1], wide[1:][e2]]) + 1e-9
    A = area[m] + 1e-12
    S = T[m] * A[:, None]
    lab = np.arange(len(A))
    rng = np.random.default_rng(1)

    def tidy(r, s, L):
        n = len(A)
        lo, hi = np.minimum(r, s), np.maximum(r, s)
        ok = lo != hi
        u, i = np.unique(lo[ok].astype(np.int64) * n + hi[ok], return_inverse=True)
        return u // n, u % n, np.bincount(i, L[ok])

    def once(limit, small=None):
        nonlocal r, s, L, A, S, lab
        if not len(r):
            return False
        M = S / A[:, None]
        c = A[r] * A[s] / (A[r] + A[s]) * ((M[r] - M[s]) ** 2).sum(1) / L
        c = c if small is None else np.where((A[r] < small) | (A[s] < small), c, np.inf)
        c = c + (1e-9 + .01 * np.minimum(c, start)) * rng.random(len(c))
        best = np.full(len(A), np.inf)
        np.minimum.at(best, r, c)
        np.minimum.at(best, s, c)
        go = (c <= best[r]) & (c <= best[s]) & (c < limit)
        if not go.any():
            return False
        to = np.arange(len(A))
        to[s[go]] = r[go]
        keep = to == np.arange(len(A))
        new = np.cumsum(keep) - 1
        to = new[to]
        k = int(keep.sum())
        A = np.bincount(to, A, k)
        S = np.stack([np.bincount(to, S[:, i], k) for i in range(S.shape[1])], 1)
        lab = to[lab]
        r, s, L = tidy(to[r], to[s], L)
        return True

    limit = start * .02
    while limit <= start * 1.01:
        while once(limit):
            pass
        limit *= 2.2
    while once(9e99, least):
        pass
    while len(A) > most:
        limit *= 1.25
        while once(limit):
            pass
    out = np.full(m.shape, -1)
    out[m] = lab
    return out


def even_spots(lab, s):
    """Smoother borders between spots: every pixel goes to the spot there is most of round it."""
    m = lab >= 0
    best, who = np.zeros(lab.shape), lab.copy()
    for i in range(lab.max() + 1):
        q = lab == i
        ys, xs = np.nonzero(q)
        if not len(ys):
            continue
        r = int(3 * s) + 1
        b = np.s_[max(ys.min() - r, 0):ys.max() + r + 1, max(xs.min() - r, 0):xs.max() + r + 1]
        v = soft(q[b].astype(float), s)
        g = v > best[b]
        best[b][g] = v[g]
        who[b][g] = i
    return np.where(m, who, -1)
