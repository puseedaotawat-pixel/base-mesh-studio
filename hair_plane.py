"""Triangles of points in a plane, with given lines as edges of them."""
import numpy as np


def turn(a, b, c):
    """Twice the area of a triangle: positive where the way a, b, c turns to the left."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def delaunay(p):
    """Triangles of points, turning to the left, by adding one point after the other (Bowyer and Watson)."""
    n, far = len(p), max(np.ptp(p, axis=0).max(), 1.) * 50
    q = np.concatenate([p, (p.max(0) + p.min(0)) / 2 + np.array([[-far, -far], [far, -far], [0, far]])])
    # The triangles, and the middle and the squared radius of the circle through the corners of each
    T, C, R = np.zeros((0, 3), int), np.zeros((0, 2)), np.zeros(0)

    def add(t):
        nonlocal T, C, R
        t = np.array(t, int)
        a, b, c = q[t[:, 0]], q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]
        d, bb, cc = 2 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]), (b ** 2).sum(1), (c ** 2).sum(1)
        d = np.where(np.abs(d) < 1e-12, 1e-12, d)
        o = np.stack([(c[:, 1] * bb - b[:, 1] * cc) / d, (b[:, 0] * cc - c[:, 0] * bb) / d], 1)
        T, C, R = np.concatenate([T, t]), np.concatenate([C, a + o]), np.concatenate([R, (o ** 2).sum(1)])

    add([(n, n + 1, n + 2)])
    for i in np.random.default_rng(0).permutation(n):
        gone, rim = ((C - q[i]) ** 2).sum(1) < R * (1 - 1e-12), {}
        for t in T[gone].tolist():
            for k in range(3):
                a, b = t[k], t[(k + 1) % 3]
                if (b, a) in rim:
                    del rim[b, a]
                else:
                    rim[a, b] = True
        T, C, R = T[~gone], C[~gone], R[~gone]
        add([(a, b, i) for a, b in rim])
    return T[(T < n).all(1)]


def with_lines(p, lines):
    """Delaunay triangles in which every line (a pair of numbers of points) is an edge, by turning the edges it
    crosses (Sloan). Also gives the lines that did not come out."""
    T, at, lost = delaunay(p).tolist(), {}, []

    def put(i):
        for k in range(3):
            at[T[i][k], T[i][(k + 1) % 3]] = i

    def flip(a, b):
        """The other diagonal of the two triangles at the edge a-b: its ends; None if there are not two, False if
        their figure is not convex."""
        i, j = at.get((a, b)), at.get((b, a))
        if i is None or j is None:
            return None
        c, d = (next(v for v in T[t] if v not in (a, b)) for t in (i, j))
        if turn(p[c], p[a], p[d]) <= 1e-9 or turn(p[d], p[b], p[c]) <= 1e-9:
            return False
        for t in (T[i], T[j]):
            for k in range(3):
                at.pop((t[k], t[(k + 1) % 3]), None)
        T[i], T[j] = [a, d, c], [d, b, c]
        put(i)
        put(j)
        return c, d

    def cross(a, b, c, d):
        return (len({a, b, c, d}) == 4 and turn(p[a], p[b], p[c]) * turn(p[a], p[b], p[d]) < 0
                and turn(p[c], p[d], p[a]) * turn(p[c], p[d], p[b]) < 0)

    for i in range(len(T)):
        put(i)
    for a, b in lines:
        if a == b or (a, b) in at or (b, a) in at:
            continue
        todo, tries = [e for e in at if e[0] < e[1] and cross(a, b, *e)], 0
        while todo and tries < 4000:
            tries, e = tries + 1, todo.pop(0)
            new = flip(*e)
            if new is False:
                todo.append(e)
            elif new and cross(a, b, *new):
                todo.append(new)
        if (a, b) not in at and (b, a) not in at:
            lost.append((a, b))
    return np.array(T), lost


def inside(p, q, lines):
    """Which points p lie inside closed lines (pairs of numbers of q), by counting crossings."""
    a, b, y, x = q[lines[:, 0]], q[lines[:, 1]], p[:, 0, None], p[:, 1, None]
    cross = (a[:, 0] > y) != (b[:, 0] > y)
    at = a[:, 1] + (y - a[:, 0]) / np.where(cross, b[:, 0] - a[:, 0], 1.) * (b[:, 1] - a[:, 1])
    return (cross & (at > x)).sum(1) % 2 == 1


def filling(q, rim, more=()):
    """Triangles inside the closed lines `rim` (pairs of numbers of q), with the lines `more` as edges; and
    whether all of the rim came out."""
    a, n = np.arange(24) * np.pi / 12 + .01, len(q)
    ring = (q.max(0) + q.min(0)) / 2 + np.ptp(q, axis=0).max() * 1.1 * np.stack([np.cos(a), np.sin(a)], 1)
    rims = [tuple(k) for k in np.asarray(rim).tolist()]
    t, lost = with_lines(np.concatenate([q, ring]), [*rims, *more])
    t = t[(t < n).all(1)]
    s = turn(*q[t].transpose(1, 2, 0))
    t = np.where((s < 0)[:, None], t[:, ::-1], t)[np.abs(s) > 1e-9]
    return t[inside(q[t].mean(1), q, np.asarray(rim))], not set(rims) & set(lost)


def border(t):
    """The edges that only one triangle has, in its direction."""
    e, n = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), t.max() + 1
    return e[~np.isin(e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0])]


def fans(t, n):
    """The triangles at each of n points."""
    at = [[] for _ in range(n)]
    for i, tri in enumerate(t.tolist()):
        for v in tri:
            at[v].append(i)
    return at


def parted(t, n):
    """Points where fans of triangles meet by a corner only get a copy for each further fan: the triangles, and
    the point that each number stands for."""
    t, old = t.copy(), list(range(n))
    for v, around in enumerate(fans(t, n)):
        left, first = set(around), True
        while left:
            todo = [left.pop()]
            fan = set(todo)
            while todo:
                s = set(t[todo.pop()].tolist())
                near = {g for g in left if len(s & set(t[g].tolist())) >= 2}
                left -= near
                fan |= near
                todo += near
            if not first:
                for f in fan:
                    t[f][t[f] == v] = len(old)
                old.append(v)
            first = False
    return t, np.array(old)
