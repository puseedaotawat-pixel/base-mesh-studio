"""Triangles of the hair as the views see them, moved onto the hair's outline in the pictures.

Rows go down in this space, so the order of a triangle's corners that is right for the finished model looks
turned round here: see `outward`. V is a hair_views.Views.
"""
import numpy as np

from hair_pixels import away, bilinear, drop, nearest_surface, signed
from sheet import soft

CORNER = .45            # radians: an outline that turns more than this has a corner there
TIP = 1.75              # and more than this the point of a lock


def pairs(t):
    """The edges of a closed surface with the triangle on each side: points a < b, triangles f, g."""
    n = t.max() + 1
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).astype(np.int64)
    k = e.min(1) * n + e.max(1)
    o = np.argsort(k, kind="stable")
    k, f = k[o], np.tile(np.arange(len(t)), 3)[o]
    same = np.nonzero(k[1:] == k[:-1])[0]
    return k[same] // n, k[same] % n, f[same], f[same + 1]


def outward(p, t):
    """The normals and the areas of triangles, pointing out of a finished piece."""
    n = -np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    a = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(a, 1e-12), a[:, 0] / 2


def tube(line, half, sides):
    """A closed tube round a line of points, ending in a tip. half: its radius at every point."""
    p, h = np.asarray(line, float), np.asarray(half, float)
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    a = np.cross(d[0], (0, 0, 1.))
    a = a / np.linalg.norm(a) if np.linalg.norm(a) > .1 else np.array([1., 0, 0])
    w = np.arange(sides) * 2 * np.pi / sides + np.pi / sides
    rings = []
    for i in range(len(p) - 1):
        a = a - d[i] * (a @ d[i])
        a /= np.linalg.norm(a)
        rings.append(p[i] + h[i] * (np.cos(w)[:, None] * a + np.sin(w)[:, None] * np.cross(d[i], a)))
    n = len(rings)
    x, t, tip, foot = np.concatenate([*rings, p[-1:], p[:1]]), [], n * sides, n * sides + 1
    for i in range(n - 1):
        for j in range(sides):
            k = (j + 1) % sides
            q, r, s, o = i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j
            t += [(q, r, s), (q, s, o)]
    for j in range(sides):
        k = (j + 1) % sides
        t += [((n - 1) * sides + j, (n - 1) * sides + k, tip), (k, j, foot)]
    t = np.array(t)
    c = x[t].mean(1)
    middle = p[np.linalg.norm(c[:, None] - p[None], axis=2).argmin(1)]
    return (x, t) if ((c - middle) * outward(x, t)[0]).sum(1).mean() > 0 else (x, t[:, ::-1])


# ------------------------------------------------------------------ outlines

def outline(m):
    """The borders of a mask as closed lines of the corners of pixels (x, y), the mask on the right hand."""
    p, out = np.pad(m, 1), {}
    for y, x in np.argwhere(p[1:, :] & ~p[:-1, :]):
        out.setdefault((x, y + 1), []).append((x + 1, y + 1))
    for y, x in np.argwhere(p[:-1, :] & ~p[1:, :]):
        out.setdefault((x + 1, y + 1), []).append((x, y + 1))
    for y, x in np.argwhere(p[:, 1:] & ~p[:, :-1]):
        out.setdefault((x + 1, y + 1), []).append((x + 1, y))
    for y, x in np.argwhere(p[:, :-1] & ~p[:, 1:]):
        out.setdefault((x + 1, y), []).append((x + 1, y + 1))
    lines = []
    while out:
        a = next(iter(out))
        line = [a]
        while True:
            b = out[line[-1]].pop()
            if not out[line[-1]]:
                del out[line[-1]]
            if b == a:
                break
            line.append(b)
        lines.append(np.array(line, float) - 1)
    return lines


def corners(line, tol):
    """The points of a closed line that keep it within tol (Douglas and Peucker)."""
    n = len(line)
    line = np.roll(line, -int(((line - line.mean(0)) ** 2).sum(1).argmax()), 0)
    b = int(((line - line[0]) ** 2).sum(1).argmax())
    q, keep, todo = np.concatenate([line, line[:1]]), {0, b}, [(0, b), (b, n)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        d, v = q[j] - q[i], q[i + 1:j] - q[i]
        w = np.abs(v[:, 0] * d[1] - v[:, 1] * d[0]) / max(np.hypot(*d), 1e-9)
        k = int(w.argmax())
        if w[k] > tol:
            k += i + 1
            keep.add(k)
            todo += [(i, k), (k, j)]
    return line[sorted(keep)]


def pointed(line, short):
    """Two corners close together at the end of a lock become one: where its two edges meet, if that is near."""
    line, i = [np.asarray(p, float) for p in line], 0
    cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
    bend = lambda a, b: np.arctan2(cross(a, b), a @ b)
    while i < len(line) and len(line) > 4:
        n = len(line)
        p, a, b, q = (line[(i + j) % n] for j in (-1, 0, 1, 2))
        d0, d1, d2 = a - p, b - a, q - b
        t0, t1, size = bend(d0, d1), bend(d1, d2), np.hypot(*d1)
        if size < short and min(np.hypot(*d0), np.hypot(*d2)) > size and t0 * t1 > 0 and abs(t0 + t1) > 1.9:
            x = middle = (a + b) / 2
            if abs(cross(d0, d2)) > 1e-6:
                s = cross(q - p, d2) / cross(d0, d2)
                x = p + d0 * s if np.hypot(*p + d0 * s - middle) < 1.2 * short and s > 0 else middle
            line[i] = x
            line.pop((i + 1) % n)
            i = max(i - 1, 0)
            continue
        i += 1
    return np.array(line)


def sharp(m, u, least=1.5):
    """The points of the locks at a mask's edge (x, y): its corners that stick out and bend by at least this angle."""
    out = [np.zeros((0, 2))]
    for l in outline(m):
        if len(l) > .6 * u:
            q = pointed(corners(l, .04 * u), .1 * u)
            a, b = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q
            turn = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
            out.append(q[(turn > least) & (np.minimum(np.hypot(*a.T), np.hypot(*b.T)) > .08 * u)])
    return np.concatenate(out)


# ------------------------------------------------------------------ what the views see

def across(V, k, p):
    """Points as a view has them: column, row, and how near."""
    if k == "side":
        return p[:, 2] + V.W, p[:, 1], np.abs(p[:, 0])
    return p[:, 0] + V.W, p[:, 1], p[:, 2] * (-1 if k == "back" else 1)


def drawn(V, parts, k):
    """What a view sees of the parts, a list of (points, triangles): for each pixel 0 the body, 1.. the parts, -1
    nothing; and how near that is."""
    best = V.depth[k].copy()
    who = np.where(np.isfinite(best), 0, -1)
    for j, (x, t) in enumerate(parts):
        d = nearest_surface(*across(V, k, x), t, best.shape)
        who[d > best] = j + 1
        best = np.maximum(best, d)
    return who, best


def seen(V, parts):
    """What every view sees of the parts: see `drawn`."""
    return {k: drawn(V, parts, k)[0] for k in V.mask}


def islands(x, t):
    """The closed pieces a mesh consists of, each as (points, triangles)."""
    root = np.arange(len(x))
    while True:
        low, new = root[t].min(1), root.copy()
        for i in range(3):
            np.minimum.at(new, t[:, i], low)
        new = new[new]
        if (new == root).all():
            break
        root = new
    out = []
    for r in np.unique(root[t[:, 0]]):
        used, num = np.unique(t[root[t[:, 0]] == r], return_inverse=True)
        out.append((x[used], num.reshape(-1, 3)))
    return out


def worth(V, parts, more, least=.012, each=.0015):
    """Those of some more pieces that are worth having beside the parts: one adds more of the picture's hair to the
    views than it shows where there is none. How much more it has to be, in units squared: least, and each for every
    triangle."""
    out, now = [], {k: drawn(V, parts, k) for k in V.mask}
    for piece in more:
        new, gain = {k: nearest_surface(*across(V, k, piece[0]), piece[1], near.shape) for k, (_, near) in now.items()}, 0
        for k, (who, near) in now.items():
            on, m = (new[k] > near) & (who < 1), V.mask[k]
            gain += (on & m).sum() - (on & ~m & ~V.unsure[k]).sum()
        if gain > max(least, each * len(piece[1])) * V.u ** 2:
            out.append(piece)
            now = {k: (np.where(new[k] > near, 1, who), np.maximum(new[k], near)) for k, (who, near) in now.items()}
    return out


def faced(V, parts, more, least=.006, each=.0005):
    """Those of some thin layers on the skin that show more of the picture's hair, each beside the parts alone: the twin
    on the other side of the head shows in the side view as much. The view that sees the most of a layer looks straight
    at it; to the others, which look along the skin, a layer that stands out over the hair's edge is half a mistake.
    A layer that shows only a little more is kept if its twin is."""
    now, gains = {k: drawn(V, parts, k) for k in V.mask}, []
    for piece in more:
        good, bad = {}, {}
        for k, (who, near) in now.items():
            on = (nearest_surface(*across(V, k, piece[0]), piece[1], near.shape) > near) & (who < 1)
            good[k], bad[k] = (on & V.mask[k]).sum(), (on & ~V.mask[k] & ~V.unsure[k]).sum()
        best = max(good, key=good.get)
        gain = good[best] - bad[best] - sum(n for k, n in bad.items() if k != best) / 2
        gains.append(gain / V.u ** 2 / max(least, each * len(piece[1])))
    middle = [p.mean(0) for p, _ in more]
    twin = lambda i: any(g > 1 and np.linalg.norm(m * (-1, 1, 1) - middle[i]) < .15 * V.u for g, m in zip(gains, middle))
    return [piece for i, piece in enumerate(more) if gains[i] > 1 or gains[i] > 0 and twin(i)]


def overlap(V, parts):
    """How well the hair covers the picture's, for every view: the pixels common to both, as a share of those
    of either; what lies under something worn does not count."""
    out = {}
    for k, who in seen(V, parts).items():
        m = V.mask[k]
        who = (who > 0) & ~(V.unsure[k] & ~m)
        out[k] = round(float((who & m).sum() / max((who | m).sum(), 1)), 3)
    return out


# ------------------------------------------------------------------ onto the outline

def edge_of(V, k, tol, tips, leave=None):
    """The hair's outlines in a view as few straight lines (across, row), and the places whose edge is not the hair's
    own. tol: how closely they are followed, in units; tips: whether the points of locks are sharp; leave: see
    `fitted`."""
    u = V.u
    e = drop(soft(V.mask[k].astype(float), max(.8, .02 * u)) > .5, (.12 * u) ** 2)
    e = ~drop(~e, (.1 * u) ** 2)
    lines = [corners(l - (V.W, 0), tol * u) for l in outline(e) if len(l) > .6 * u]
    off = away(~V.worn[k], .15 * u) < .1 * u
    return [pointed(l, .1 * u) for l in lines] if tips else lines, off | leave[k] if leave else off


def fitted(V, parts, tol=.035, reach=.2, turns=2, tips=0., leave=None):
    """The parts with those points moved that make the hair's outline: the picture's corners each take the
    nearest one, the others go to the nearest place of the edge. The rows are for the front and the back view to
    say: the side view moves their points ahead or back only. Lengths in units: tol, how closely the edge is
    followed; reach, how far a point may go; tips, how far one may go to the point of a lock. leave: for every view
    the places whose edge is not for these parts."""
    u, W, parts = V.u, V.W, [(x.copy(), t) for x, t in parts]
    edges = {k: edge_of(V, k, tol, tips > 0, leave) for k in V.mask}
    for _ in range(turns):
        rows = [np.zeros(len(x), bool) for x, _ in parts]
        for k in sorted(edges, key="side".__eq__):
            lines, worn = edges[k]
            shown = drawn(V, parts, k)
            for part, (x, t) in enumerate(parts):
                a, b, f, g = pairs(t)
                n = outward(x, t)[0]
                view = n[:, 2] * (-1 if k == "back" else 1)
                if k == "side":
                    view = np.abs(n[:, 0]) * np.sign(n[:, 0] * x[t].mean(1)[:, 0])
                turned = (view[f] > 1e-3) != (view[g] > 1e-3)
                on = np.zeros(len(x), bool)
                on[a[turned]] = on[b[turned]] = True
                edge, first = at_edge(V, k, x, *shown)
                who, hold = np.nonzero(on & edge)[0], rows[part] & (k == "side")
                if len(who):
                    col, row, _ = across(V, k, x[who])
                    p = np.stack([col - W, row], 1)
                    move, got = moves(V, k, p, lines, worn, reach, tips, hold[who])
                    parts[part] = carried(x, t, who, move, got, (a, b), 2 if k == "side" else 0, u, hold), t
                rows[part] |= first
    return parts


def at_edge(V, k, x, who, near):
    """Which points lie at the edge of what a view sees of the model (see `drawn`), and which of them it sees."""
    u, (col, row, d) = V.u, across(V, k, x)
    edge = np.abs(bilinear(signed(who > 0, .1 * u), row - .5, col - .5)) < .07 * u
    place = np.clip(row.astype(int), 0, V.R - 1), np.clip(col.astype(int), 0, 2 * V.W - 1)
    return edge, edge & (d > near[place] - .15 * u)


def moves(V, k, p, lines, worn, reach, tips, hold):
    """Where the points p of the model's outline go in a view: their moves, and which of them have one. hold: those
    that stay in their row."""
    u, W = V.u, V.W
    move, got = np.zeros((len(p), 2)), np.zeros(len(p), bool)
    pixel = lambda q: (int(np.clip(q[1], 0, V.R - 1)), int(np.clip(q[0] + W, 0, 2 * W - 1)))
    for line in lines:
        d0, d1 = line - np.roll(line, 1, 0), np.roll(line, -1, 0) - line
        bend = np.abs(np.arctan2(d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0], (d0 * d1).sum(1)))
        size = np.minimum(np.hypot(*d0.T), np.hypot(*d1.T))
        for i in np.argsort(-bend * np.minimum(size, .5 * u)):
            if bend[i] < CORNER or size[i] < .08 * u or worn[pixel(line[i])]:
                continue
            gap, far = line[i] - p, reach * u
            d = np.hypot(*gap.T)
            d[got | hold & (np.abs(gap[:, 1]) > .05 * u)] = 9e9
            if tips and bend[i] > TIP and np.isfinite(V.depth[k][pixel(line[i])]):
                # The point of a lock is reached from further back, along the way it points
                w = d0[i] / max(np.hypot(*d0[i]), 1e-9) - d1[i] / max(np.hypot(*d1[i]), 1e-9)
                w /= max(np.hypot(*w), 1e-9)
                far, d = tips * u, np.where((gap @ w > .75 * np.hypot(*gap.T)) | (d < reach * u), d, 9e9)
            j = int(d.argmin())
            if d[j] < far:
                got[j], move[j] = True, line[i] - p[j]
    for j in np.nonzero(~got)[0]:
        best = None
        for line in lines:
            q = np.roll(line, -1, 0) - line
            w = np.clip(((p[j] - line) * q).sum(1) / np.maximum((q * q).sum(1), 1e-9), 0, 1)
            if hold[j]:                 # where the edge crosses its row
                w = (p[j, 1] - line[:, 1]) / np.where(np.abs(q[:, 1]) > 1e-6, q[:, 1], np.nan)
                w = np.where((w >= 0) & (w <= 1), w, np.nan)
            c = line + w[:, None] * q
            d = np.nan_to_num(np.hypot(*(c - p[j]).T), nan=9e9)
            i = int(d.argmin())
            if best is None or d[i] < best[0]:
                best = d[i], c[i]
        if best and best[0] < .6 * reach * u and not worn[pixel(best[1])]:
            got[j], move[j] = True, best[1] - p[j]
    return move, got


def carried(x, t, who, moved, has, edges, axis, u, hold):
    """The points x after some of them moved in a view (along `axis` and the rows): neighbours go along a
    little, and no triangle turns over. hold: those that stay in their row."""
    move, got = np.zeros((len(x), 2)), np.zeros(len(x), bool)
    move[who], got[who] = moved, has
    near, count = np.zeros((len(x), 2)), np.zeros(len(x))
    a, b = np.concatenate(edges), np.concatenate(edges[::-1])
    np.add.at(near, b[got[a]], move[a[got[a]]])
    np.add.at(count, b[got[a]], 1)
    rest = ~got & (count > 0)
    move[rest] = near[rest] / count[rest][:, None] * .35
    move[hold, 1] = 0
    step, (n0, a0) = np.ones(len(x)), outward(x, t)
    for i in range(7):
        y = x.copy()
        y[:, axis] += move[:, 0] * step
        y[:, 1] += move[:, 1] * step
        bad = ((n0 * outward(y, t)[0]).sum(1) < .3) & (a0 > 1e-6 * u * u)
        if not bad.any() or i == 6:
            break
        step[np.unique(t[bad])] *= .5 if i < 5 else 0
    return y
