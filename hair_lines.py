"""The locks of a hair as its pictures show them: areas between the dark lines, each with its root and its point.

A lock is lighter than the lines and shadows that part it from its neighbours. Where the light has a valley there is a
line (valleys); the hair is flooded from its even places up to the lines (basins), and neighbours that no real line
parts become one (areas). The locks run away from the crown, the place where most of them meet.
"""
import heapq

import numpy as np

from hair_pixels import labels, opened
from sheet import soft

FINE = .02              # the width of a line, in units
LINE = .014             # how deep the valley between two locks is at least, on the average along their border
SHINE = .3              # what is lighter than the middle tone by more than this is shine, as a logarithm
BIG = .7                # an area so large, in units squared, is looked at again for weaker lines
LEAST = .05             # a lock is at least so large, in units squared


def spread(a, m, far):
    """The values of a picture carried out of a mask, as far as `far` pixels."""
    a, m = np.where(m, a, 0.), m.astype(float)
    for _ in range(far):
        w = sum(np.roll(m, d, (0, 1)) for d in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        s = sum(np.roll(a * m, d, (0, 1)) for d in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        new = (m == 0) & (w > 0)
        a[new] = s[new] / w[new]
        m[new] = 1
    return a


def valleys(pic, m, s):
    """How sharply the light bends upwards across the steepest way, for the pixels of a mask. Shine is left out: its
    edges are none of the locks'."""
    light = np.log(np.maximum(soft(pic @ np.array([.3, .59, .11]), .4), 6))
    light = np.minimum(light, np.median(light[m]) + SHINE)
    light = soft(spread(light, m, int(4 * s) + 3), s)
    down, across = np.gradient(light)
    (yy, _), (xy, xx) = np.gradient(down), np.gradient(across)
    return np.maximum((xx + yy) / 2 + np.hypot((xx - yy) / 2, xy), 0) * s * s * m


def basins(v, m):
    """The number of the basin of each pixel of a mask: flooded from the lowest places of v."""
    H, W = v.shape
    q = np.where(m, (v / .002).astype(int), 10 ** 6)
    q = np.pad(q, 1, constant_values=10 ** 6)
    low = labels(m & (q[1:-1, 1:-1] <= 1))
    lab, heap, n = np.pad(low, 1), [], int(low.max())
    way, inside = (1, -1, W + 2, -W - 2), np.pad(m, 1).ravel()
    flat, level = lab.ravel(), q.ravel()
    for i in np.nonzero(flat)[0].tolist():
        for d in way:
            if inside[i + d] and not flat[i + d]:
                heapq.heappush(heap, (int(level[i + d]), len(heap), i + d, int(flat[i])))
    count = len(heap)
    while heap:
        _, _, i, k = heapq.heappop(heap)
        if flat[i]:
            continue
        flat[i] = k
        for d in way:
            if inside[i + d] and not flat[i + d]:
                count += 1
                heapq.heappush(heap, (int(level[i + d]), count, i + d, k))
    lab = flat.reshape(H + 2, W + 2)[1:-1, 1:-1]
    rest = labels(m & (lab == 0))
    return np.where(rest > 0, rest + n, lab)


def areas(v, lab, u, line=LINE, least=LEAST):
    """Basins with a real line between them: the neighbours with the weakest border grow together."""
    size, near = dict(enumerate(np.bincount(lab.ravel()).tolist())), {}
    size.pop(0, None)
    for a, b, va, vb in ((lab[1:], lab[:-1], v[1:], v[:-1]), (lab[:, 1:], lab[:, :-1], v[:, 1:], v[:, :-1])):
        e = (a != b) & (a > 0) & (b > 0)
        for i, j, h in zip(a[e].tolist(), b[e].tolist(), np.minimum(np.maximum(va, vb)[e], .06).tolist()):
            for p, q in ((i, j), (j, i)):
                s = near.setdefault(p, {}).setdefault(q, [0., 0])
                s[0] += h
                s[1] += 1
    to, small = {i: i for i in size}, least * u * u
    cost = lambda i, j: near[i][j][0] / near[i][j][1] - (.03 if min(size[i], size[j]) < small else 0)
    heap = [(cost(i, j), i, j) for i in near for j in near[i] if i < j]
    heapq.heapify(heap)
    while heap:
        c, i, j = heapq.heappop(heap)
        if i not in size or j not in size or j not in near.get(i, {}) or abs(cost(i, j) - c) > 1e-9:
            continue
        if c > line:
            break
        size[i] += size.pop(j)
        to[j] = i
        near[i].pop(j)
        for k, s in near.pop(j).items():
            if k == i:
                continue
            near[k].pop(j)
            t = near[i].setdefault(k, [0., 0])
            t[0], t[1] = t[0] + s[0], t[1] + s[1]
            near[k][i] = t
        for k in near[i]:
            heapq.heappush(heap, (cost(min(i, k), max(i, k)), min(i, k), max(i, k)))
    def top(i):
        while to[i] != i:
            i = to[i]
        return i
    table = np.zeros(lab.max() + 1, int)
    names = {k: n + 1 for n, k in enumerate(sorted({top(i) for i in to}))}
    for i in to:
        table[i] = names[top(i)]
    return table[lab]


def divided(V, k, hair=None):
    """The number of the lock each pixel of a view belongs to, and the valleys. hair: which pixels."""
    m, u = V.mask[k] if hair is None else hair, V.u
    v = valleys(V.pic[k], m, max(1., FINE * u))
    fine = basins(v, m)
    lab = areas(v, fine, u)
    for line in (.7 * LINE, .5 * LINE):
        n = np.bincount(lab.ravel())
        for i in np.nonzero(n > BIG * u * u)[0]:
            if i:
                new = areas(v, np.where(lab == i, fine, 0), u, line)
                lab = np.where(new > 1, new + lab.max(), lab)
    return np.unique(lab, return_inverse=True)[1].reshape(lab.shape), v


# ------------------------------------------------------------------ from areas to locks

def alike(pic, m, far=.045):
    """Which pixels have the colour of the hair, compared with the others as light as they are."""
    pic = np.stack([soft(pic[..., i], .7) for i in range(3)], -1)
    light = pic.sum(-1)
    share = pic / np.maximum(light, 1)[..., None]
    cut = np.quantile(light[m], np.linspace(.02, .98, 8))
    rows = [(np.median(light[q]), *np.median(share[q], 0)) for a, b in zip(cut, cut[1:]) for q in [m & (light >= a) & (light <= b)]]
    rows = np.array(rows)
    usual = np.stack([np.interp(light, rows[:, 0], rows[:, i]) for i in (1, 2, 3)], -1)
    return np.abs(share - usual).max(-1) < far


def tidy(lab, V, k, small=.13):
    """Areas without what has not the colour of hair, and the small ones with the neighbour they touch most: the dark
    side below a point belongs to its lock. Also which pixels are of the areas themselves."""
    pic, u = V.pic[k], V.u
    share = pic / np.maximum(pic.sum(-1, keepdims=True), 1)
    usual = np.median(share[lab > 0], 0)
    for i in range(1, lab.max() + 1):
        on = lab == i
        if not on.any():
            continue
        far, bright = np.abs(np.median(share[on], 0) - usual).max(), pic[on].mean() / np.median(pic[lab > 0])
        if far > .08 or far > .05 and bright > 1.15 or bright > 2.2:
            lab[on] = 0
    own = np.ones(lab.shape, bool)
    for i in sorted(range(1, lab.max() + 1), key=lambda i: (lab == i).sum()):
        on = lab == i
        if on.any() and on.sum() < small * u * u:
            near = np.concatenate([np.roll(lab, d, (0, 1))[on] for d in ((1, 0), (-1, 0), (0, 1), (0, -1))])
            n = np.bincount(near[(near != i) & (near > 0)], minlength=1)
            # Two that touch only by an end are two locks
            if n.max() > (1.4 if on.sum() > LEAST * u * u else .8) * on.sum() ** .5:
                lab[on] = n.argmax()
                own[on] = False
    return lab, own


def crown(lab, V, S):
    """The place of a view where most areas meet, on the upper part of the hair: the locks start there."""
    r, best = .16 * V.u, None
    n = np.bincount(lab.ravel())
    disc = [(y, x) for y in range(-int(r), int(r) + 1, 2) for x in range(-int(r), int(r) + 1, 2) if y * y + x * x <= r * r]
    for y, x in np.argwhere((lab > 0) & (V.y < S.top + .8 * V.u))[::7]:
        got = {int(lab[min(max(y + a, 0), V.R - 1), min(max(x + b, 0), 2 * V.W - 1)]) for a, b in disc} - {0}
        score = sum(n[i] > .08 * V.u ** 2 for i in got) - .3 * (y - S.top) / V.u
        if best is None or score > best[0]:
            best = score, y, x
    return np.array(best[1:], float)


def steps(on, start):
    """How far the places of an area lie from one of them, on ways inside of it."""
    far, heap = np.full(on.shape, np.inf), [(0., *map(int, start))]
    far[tuple(start)] = 0
    ways = [(a, b, float(np.hypot(a, b))) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    ways += [(a, b, 5 ** .5) for a, b in ((1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1))]
    H, W = on.shape
    while heap:
        d, y, x = heapq.heappop(heap)
        if d > far[y, x]:
            continue
        for a, b, l in ways:
            p, q = y + a, x + b
            if 0 <= p < H and 0 <= q < W and on[p, q] and d + l < far[p, q] - 1e-9:
                far[p, q] = d + l
                heapq.heappush(heap, (d + l, p, q))
    return far


def points(on, far, u, least=.17):
    """The ends of an area which stand out by themselves, seen from its root: [(place, how far)], and `far` where each
    of them meets a farther one."""
    order = np.argwhere(on & np.isfinite(far))
    order = order[np.argsort(-far[tuple(order.T)], kind="stable")]
    of, top, out = np.full(on.shape, -1), [], []
    H, W = on.shape
    def root(i):
        while top[i][2] != i:
            i = top[i][2]
        return i
    for y, x in order.tolist():
        near = {root(of[y + a, x + b]) for a in (-1, 0, 1) for b in (-1, 0, 1)
                if 0 <= y + a < H and 0 <= x + b < W and of[y + a, x + b] >= 0}
        if not near:
            top.append([(y, x), far[y, x], len(top)])
            of[y, x] = len(top) - 1
            continue
        near = sorted(near, key=lambda i: -top[i][1])
        of[y, x] = near[0]
        for i in near[1:]:
            if top[i][1] - far[y, x] > least * u:
                out.append(top[i][0])
            top[i][2] = near[0]
    return [top[root(0)][0]] + out if top else []


def pieces(on, middle, u):
    """An area with several points falls apart into a lock for each: every place goes to the point on whose way from
    the root it lies."""
    ys, xs = np.nonzero(on)
    p = np.stack([ys, xs], 1)
    near = tuple(p[((p - middle) ** 2).sum(1).argmin()])
    far = steps(on, near)
    tips = points(on, far, u)
    if len(tips) < 2:
        return [on]
    around = np.stack([steps(on, t) + far - far[t] for t in tips])
    around[~np.isfinite(around)] = 9e9
    who = around.argmin(0)
    return [on & (who == i) for i in range(len(tips))]


class Strip:
    """An area as a lock: `rings` of its two edges (x, row) from the root on, `tip` its point, `wide` its width."""
    def __init__(self, on, own, middle, V):
        """own: the pixels of the areas themselves, without what tidy() gave them."""
        u, W = V.u, V.W
        ys, xs = np.nonzero(on)
        y0, x0 = ys.min(), xs.min()
        box = on[y0:ys.max() + 1, x0:xs.max() + 1]
        p = np.stack([ys - y0, xs - x0], 1)
        c = middle - (y0, x0)
        d = steps(box, p[((p - c) ** 2).sum(1).argmin()])
        d[~np.isfinite(d)] = -1
        # Its point: the farthest place, of all of it or of its main part, whichever is the sharper one
        ends = [np.unravel_index(np.where(m, d, -1).argmax(), d.shape) for m in (box, box & own[y0:ys.max() + 1, x0:xs.max() + 1])]
        ways = [steps(box, e) for e in ends]
        room = [(w < .15 * u).sum() for w in ways]
        far, tip = (ways[0], ends[0]) if room[0] < .7 * room[1] else (ways[1], ends[1])
        inside = np.isfinite(far)
        # The root lies on the other side of it, as near to the crown as it goes
        reach = np.where(inside, far - .6 * np.hypot(*(np.indices(box.shape) - c[:, None, None])), -np.inf)
        root = np.unravel_index(reach.argmax(), far.shape)
        self.long = L = float(far[root])
        self.size, self.rings, n = len(p), [], int(np.clip(round(L / (.26 * u)), 2, 5))
        self.at = np.array([xs.mean() - W + .5, ys.mean() + .5])
        self.tip = np.array([tip[1] + x0 - W + .5, tip[0] + y0 + .5])
        last = self.tip
        for i in range(n):
            s = L * (.18 + .76 * i / max(n - 1, 1))
            q = np.argwhere(inside & (np.abs(far - s) < 1.1))
            if len(q) < 2:
                continue
            q = np.stack([q[:, 1] + x0 - W + .5, q[:, 0] + y0 + .5], 1)
            way = q.mean(0) - last
            way /= max(np.linalg.norm(way), 1e-9)
            side = q @ np.array([-way[1], way[0]])
            a, b = q[side.argmin()], q[side.argmax()]
            self.rings.insert(0, (a, b))
            last = (a + b) / 2
        self.wide = max((np.linalg.norm(a - b) for a, b in self.rings), default=0.)


def strips(V, S, k, least=.05):
    """The locks of a view, the areas of the pixels, and the crown."""
    clean = V.mask[k] & ~V.skinny[k]
    clean = opened(clean & alike(V.pic[k], clean), .02 * V.u)
    lab, own = tidy(divided(V, k, clean)[0], V, k)
    middle, out, new = crown(lab, V, S), [], np.zeros_like(lab)
    for i in range(1, lab.max() + 1):
        whole = labels(lab == i)
        for j in range(1, whole.max() + 1):
            if (whole == j).sum() < least * V.u ** 2:
                continue
            for on in pieces(whole == j, middle, V.u):
                if on.sum() < least * V.u ** 2:
                    continue
                s = Strip(on, own, middle, V)
                new[on] = len(out) + 1
                if len(s.rings) >= 2:
                    s.on, s.view = on, k
                    s.light = float(np.median(V.pic[k][on] @ np.array([.3, .59, .11])))
                    out.append(s)
    return out, new, middle
