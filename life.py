"""The base bodies that realistic.py works from: bodies/life_<kind>.glb, one closed skin each, without marks.

    python life.py [woman] [man]          writes bodies/measures_<kind>.json

laid() lays the corners of a smooth base onto such a body.

Measures them in every direction: rows of the marks, widths and depths of the trunk and the legs by row,
the arms along their axis, the head, the hand and the foot. All are shares of the body's height; rows count
from the crown down, x from the middle, z forwards. Both sides count alike.
"""
import json
import struct
import sys
from functools import lru_cache

import numpy as np

import character

BODIES = character.HERE / "bodies"
STAND = .07          # the ankles stand this far from the middle
SOLE = .996         # the row of the flat of the foot: below it the body's rounds off
STEP = .01          # the rows that are measured
SOFT = .016         # over this distance corners move alike where a shape of their own is kept
# What no outline tells was read from the bodies by eye: the arm's joints (from the middle), the rows of the shoulder,
# the hip joint, the knee, the ankle and the brows, the rows and the depth between which the ears are
SEEN = dict(woman=dict(shoulder=(.092, .205), arm=(.178, .3, .4068), knuckle=.345, hip=.44, knee=.685, ankle=.88, brow=.062, ear=(.066, .102, -.024, .006)),
            man=dict(shoulder=(.115, .208), arm=(.22, .352, .4675), knuckle=.424, hip=.46, knee=.695, ankle=.9, brow=.06, ear=(.064, .106, -.040, -.008)))


@lru_cache(None)
def skin(kind):
    """(corners, triangles) of a body, corners as [from the middle, row, forwards]."""
    b = (BODIES / f"life_{kind}.glb").read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j, d = json.loads(b[20:20 + n]), b[28 + n:]

    def numbers(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        k = {"VEC3": 3, "SCALAR": 1}[a["type"]]
        t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]
        return np.frombuffer(d, t, a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)
    q = j["meshes"][0]["primitives"][0]
    p, back = np.unique(np.round(numbers(q["attributes"]["POSITION"]).astype(float), 6), axis=0, return_inverse=True)
    t = back.ravel()[numbers(q["indices"]).reshape(-1, 3).astype(int)]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    low, tall = p[:, 1].min(), np.ptp(p[:, 1])
    return np.stack([p[:, 0], low + tall - p[:, 1], p[:, 2]], 1) / tall, t[:, ::-1]


def cut(p, tris, axis, at):
    """The loops in which a plane cuts the skin, longest first."""
    s = p[:, axis] - at
    s = np.where(s == 0, 1e-9, s)
    near, start = {}, {}
    for f in tris[(s[tris].min(1) < 0) & (s[tris].max(1) > 0)]:
        a, b = [tuple(sorted((int(f[i - 1]), int(f[i])))) for i in range(3) if s[f[i - 1]] * s[f[i]] < 0]
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    left, out = dict.fromkeys(near), []
    while left:
        loop = [next(iter(left))]
        while loop[-1] in left:
            del left[loop[-1]]
            loop += [k for k in near[loop[-1]] if k in left][:1]
        e = np.array(loop)
        w = s[e[:, 0]] / (s[e[:, 0]] - s[e[:, 1]])
        out.append(p[e[:, 0]] + (p[e[:, 1]] - p[e[:, 0]]) * w[:, None])
    return sorted((q for q in out if len(q) > 5), key=lambda q: -around(q))


def around(loop):
    return float(np.linalg.norm(loop - np.roll(loop, 1, 0), axis=1).sum())


def axis(kind):
    """The arm's axis from the shoulder on: (from the middle, row, forwards). It droops a little and bends at the elbow."""
    p, t = skin(kind)
    (x0, _), (elbow, wrist, tip) = (SEEN[kind][k] for k in ("shoulder", "arm"))
    xs = np.array([x0 + .015, (x0 + elbow) / 2, elbow, (elbow + wrist) / 2, wrist])
    out = []
    for x in xs:
        both = []
        for sign in (-1, 1):
            q = next(q for q in cut(p, t, 0, sign * x) if q[:, 1].max() < .4)
            both.append([(q[:, i].min() + q[:, i].max()) / 2 for i in (1, 2)])
        out.append(np.mean(both, 0))
    return xs, np.array(out)


@lru_cache(None)
def posed(kind):
    """The skin as the smooth bases stand: arms level, legs below the hips, feet flat. Everything keeps its size."""
    p, t = skin(kind)
    see = SEEN[kind]
    xs, c = axis(kind)
    x0, row = see["shoulder"]
    x = np.abs(p[:, 0])
    on = np.clip((x - x0) / (xs[0] - x0), 0, 1) * (p[:, 1] < .4)
    q = p.copy()
    q[:, 1] += on * (row - np.interp(x, xs, c[:, 0]))
    q[:, 2] += on * (c[0, 1] - np.interp(x, xs, c[:, 1]))
    # the legs turn inwards round the hips
    joint, ankle = see["hip"], see["ankle"]
    shank = [np.abs(a[:, 0]).min() / 2 + np.abs(a[:, 0]).max() / 2 for a in cut(p, t, 1, ankle)[:2]]
    turn = (np.mean(shank) - STAND) / (ankle - joint)
    down = p[:, 1] - joint
    down = np.where(down > .04, down - .02, np.maximum(down, 0) ** 2 / .08)           # (it begins gently)
    inside = np.clip(x / .03, 0, 1)
    q[:, 0] -= np.sign(p[:, 0]) * turn * down * np.where(p[:, 1] > .4, inside, 0)
    # a raised heel comes down
    foot = p[:, 1] > ankle
    toe, heel = p[foot, 2].max(), p[foot, 2].min()
    lift = 1 - p[foot & (p[:, 2] < heel + .02), 1].max()
    q[foot, 1] += lift * np.clip((toe - .03 - p[foot, 2]) / (toe - .03 - heel - .01), 0, 1) * np.clip((p[foot, 1] - ankle) / (.97 - ankle), 0, 1)
    return q, t


def measure(kind):
    p, t = posed(kind)
    see = SEEN[kind]
    r = lambda v, n=4: np.round(np.asarray(v, float), n).tolist()
    rows = np.arange(STEP, 1, STEP)
    legs, trunk, body = {}, {}, []
    for y in rows:
        loops = cut(p, t, 1, y)
        # what lies past the shoulders is an arm; in the rows of the shoulders all is one loop
        inner = [q for q in loops if y > .4 or np.abs(q[:, 0]).min() < .5 * see["shoulder"][0]]
        sides = [q for q in inner if abs(q[:, 0].mean()) > .02 and q[:, 0].min() * q[:, 0].max() > 0]
        sides = [max((q for q in sides if q[:, 0].mean() * sign > 0), key=around, default=None) for sign in (-1, 1)]
        if y > .4 and sides[0] is not None and sides[1] is not None:
            legs[y] = [np.mean([np.abs(q[:, 0]).max() for q in sides]), np.mean([np.abs(q[:, 0]).min() for q in sides]),
                       max(q[:, 2].max() for q in sides), min(q[:, 2].min() for q in sides), np.mean([around(q) for q in sides])]
        else:
            q = max(inner, key=around)
            trunk[y] = [np.ptp(q[:, 0]) / 2, 0., q[:, 2].max(), q[:, 2].min(), around(q)]
    whole = {**trunk, **legs}
    ys = np.array(sorted(whole))
    v = np.array([whole[y] for y in ys])
    crotch = min(legs) - STEP / 2
    pick = lambda a, b, i, f: ys[(ys >= a) & (ys <= b)][int(f(v[(ys >= a) & (ys <= b), i]))]
    # under the arm the trunk is a loop of its own
    armpit = next(y for y in np.arange(.2, .3, .002) if not any(np.ptp(q[:, 0]) > 4 * see["shoulder"][0] for q in cut(p, t, 1, y)))
    marks = dict(neck=pick(.12, .18, 0, np.argmin), shoulder=see["shoulder"][1], armpit=armpit, chest=pick(armpit, .33, 2, np.argmax),
                 waist=pick(.28, .42, 0, np.argmin), seat=pick(.36, .52, 3, np.argmin), crotch=crotch, knee=see["knee"],
                 calf=pick(see["knee"], .87, 4, np.argmax), ankle=see["ankle"])
    # the arm along its axis: above and below it, ahead of it and behind it, and round it
    q = p
    x0, row = see["shoulder"]
    _, c = axis(kind)
    arm = []
    for d in np.arange(0, see["arm"][1] - x0 + .005, .005):
        both = []
        for sign in (-1, 1):
            a = next(a for a in cut(q, t, 0, sign * (x0 + d)) if a[:, 1].min() < .3)
            both.append([row - a[:, 1].min(), a[:, 1].max() - row, a[:, 2].max() - c[0, 1], c[0, 1] - a[:, 2].min(), around(a)])
        arm.append([d, *np.mean(both, 0)])
    y0, y1, z0, z1 = see["ear"]
    head = [[y, *whole_head(p, t, y, see["ear"])] for y in np.arange(.002, .165, .004)]
    e = np.abs(p[(p[:, 1] > y0 - .003) & (p[:, 1] < y1 + .003) & (p[:, 2] > z0) & (p[:, 2] < z1)])
    e = e[e[:, 0] > np.interp(e[:, 1], [h[0] for h in head], [h[1] for h in head]) + .001]
    ahead = p[(np.abs(p[:, 0]) < .012) & (p[:, 1] < .13) & (p[:, 1] > .06)]
    foot = p[p[:, 1] > .975]
    hand = np.abs(p[:, 0]) > see["arm"][1]
    palm = [a for a in cut(q, t, 0, see["knuckle"] - .01)][:1]
    return dict(height=1, marks=r_dict(marks), rows=dict(row=r(ys, 3), out=r(v[:, 0]), inner=r(v[:, 1]), front=r(v[:, 2]), back=r(v[:, 3]), around=r(v[:, 4])),
                arm=dict(shoulder=r([x0, row, c[0, 1]]), elbow=r(see["arm"][0] - x0), wrist=r(see["arm"][1] - x0), fingertip=r(see["arm"][2] - x0),
                         **{n: r([a[i] for a in arm]) for i, n in enumerate(("along", "above", "below", "ahead", "behind", "around"))}),
                hand=dict(length=r(see["arm"][2] - see["arm"][1]), knuckle=r(see["knuckle"] - see["arm"][1]), wide=r(np.ptp(palm[0][:, 2])), thick=r(np.ptp(palm[0][:, 1]))),
                foot=dict(length=r(np.ptp(foot[:, 2])), heel=r(foot[:, 2].min()), toe=r(foot[:, 2].max()), wide=r(np.ptp(foot[foot[:, 0] > 0, 0]))),
                head=dict(row=r([h[0] for h in head]), out=r([h[1] for h in head]), front=r([h[2] for h in head]), back=r([h[3] for h in head]), middle=r([h[4] for h in head]),
                          nose=r([ahead[ahead[:, 2].argmax(), 1], ahead[:, 2].max()]), brow=see["brow"],
                          ear=r([e[:, 1].min(), e[:, 1].max(), e[:, 0].max(), z0, z1])))


def whole_head(p, tris, y, ear):
    """(half its width without the ears, the middle line in front and behind, where it is widest)"""
    q = max(cut(p, tris, 1, y), key=around)
    q = np.concatenate([q, q * (-1, 1, 1)])
    mid = q[np.abs(q[:, 0]) < .006]
    if ear[0] - .004 < y < ear[1] + .004:
        q = q[(q[:, 2] < ear[2] - .004) | (q[:, 2] > ear[3] + .004)]
    x = np.abs(q[:, 0])
    return x.max(), mid[:, 2].max(), mid[:, 2].min(), np.median(q[x > .97 * x.max(), 2])


class Side:
    """One side of a skin, to look for its nearest points."""
    def __init__(self, p, tris, reach=.03):
        self.p, self.tris, self.reach, self.cells = p, tris, reach, {}
        self.normals, self.centres = turned(p, tris)[1], p[tris].mean(1)
        for i, c in enumerate(np.floor(self.centres / reach).astype(int)):
            self.cells.setdefault(tuple(c), []).append(i)
        self.near = lru_cache(None)(lambda c: np.array([i for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                                                        for i in self.cells.get((c[0] + x, c[1] + y, c[2] + z), ())], int))

    def nearest(self, q, n):
        """For each point the nearest one on the skin that faces its way `n`, or itself."""
        out, k = q.copy(), 20
        at, found = [], []
        for i, (v, m) in enumerate(zip(q, n)):
            near = self.near(tuple(np.floor(v / self.reach).astype(int).tolist()))
            near = near[self.normals[near] @ m > .35]
            if len(near):
                if len(near) > k:
                    near = near[np.argpartition(((self.centres[near] - v) ** 2).sum(1), k)[:k]]
                at.append(i)
                found.append(np.resize(near, k))
        if at:
            tri, v = self.tris[np.concatenate(found)], np.repeat(q[at], k, 0)
            best = closest(v, *(self.p[tri[:, j]] for j in range(3)))
            far = ((best - v) ** 2).sum(1).reshape(-1, k).argmin(1)
            out[at] = best.reshape(-1, k, 3)[np.arange(len(at)), far]
        return out


def closest(v, a, b, c):
    """The point of each triangle nearest to its v."""
    ab, ac, n = b - a, c - a, np.cross(b - a, c - a)
    nn = np.maximum((n * n).sum(1), 1e-18)
    w = v - a
    s = (np.cross(w, ac) * n).sum(1) / nn
    t = (np.cross(ab, w) * n).sum(1) / nn
    out = a + s[:, None] * ab + t[:, None] * ac
    off = (s < 0) | (t < 0) | (s + t > 1)
    if off.any():
        far = np.full(len(a), np.inf)
        for x, y in ((a, b), (b, c), (c, a)):
            k = np.clip(((v - x) * (y - x)).sum(1) / np.maximum(((y - x) ** 2).sum(1), 1e-18), 0, 1)
            e = x + k[:, None] * (y - x)
            d = ((e - v) ** 2).sum(1)
            better = off & (d < far)
            out[better], far[better] = e[better], d[better]
    return out


def turned(p, tris):
    """(the direction each corner faces, that of each triangle)"""
    f = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    v = np.zeros_like(p)
    for i in range(3):
        np.add.at(v, tris[:, i], f)
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1), 1e-15)[:, None]
    return unit(v), unit(f)


def laid(kind, p, faces, free, loose=(), carried=(), sole=(), steps=20):
    """The corners of a half skin (shares of the height, as in skin()) laid onto the body, both of whose sides count
    alike. Those in `free` come to lie on it. Those in `loose` go along as a whole: what is finer than SOFT stays as it
    is (a face that has more to it than the body's); those in `carried` only follow what is round them (ears).
    Those in `sole` stay in one plane."""
    s, st = posed(kind)
    tris = np.array([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)])
    if np.einsum("ij,ij->i", p[tris[:, 0]], np.cross(p[tris[:, 1]], p[tris[:, 2]])).sum() < 0:
        tris = tris[:, ::-1]
    volume = np.einsum("ij,ij->i", s[st[:, 0]], np.cross(s[st[:, 1]], s[st[:, 2]])).sum()
    st = st if volume > 0 else st[:, ::-1]
    sides = Side(s, st), Side(s * (-1, 1, 1), st[:, ::-1])
    near = [set() for _ in p]
    for f in faces:
        for a, b in zip(f, [*f[1:], f[0]]):
            near[a].add(b)
            near[b].add(a)
    p, free, middle, sole = p.copy(), np.array(sorted(free)), p[:, 0] == 0, np.array(sorted(sole), int)
    loose, carried = (np.array(sorted(v), int) for v in (loose, carried))
    seen = np.concatenate([free, loose])

    def alike(to):
        """The mean movement round each of these corners, those beyond the middle counted as well."""
        k = np.exp(-((p[to][:, None] - p[seen]) ** 2).sum(2) / (2 * SOFT ** 2)) + 1e-12
        m = np.exp(-((p[to][:, None] - p[seen] * (-1, 1, 1)) ** 2).sum(2) / (2 * SOFT ** 2))
        return (k @ move[seen] + m @ (move[seen] * (-1, 1, 1))) / (k + m).sum(1)[:, None]
    around = [np.array(sorted(near[i])) for i in free]

    def facing():
        n, _ = turned(p, tris)
        n[middle, 0] = 0
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-15)[:, None]
    for step in range(steps):
        n, move = facing(), np.zeros_like(p)
        move[seen] = np.mean([side.nearest(p[seen], n[seen]) for side in sides], 0) - p[seen]
        if len(loose):
            move[loose], move[carried] = alike(loose), alike(carried)
            p[loose] += move[loose]
            p[carried] += move[carried]
        soft = 1 - step / (steps - 1)
        for _ in range(int(np.ceil(6 * soft))):         # first all of it moves as one, in the end each for itself
            move[free] = .5 * move[free] + .5 * np.array([move[k].mean(0) for k in around])
        p[free] += move[free]
        slide = np.array([p[k].mean(0) for k in around]) - p[free]           # evenly spread, along the skin
        slide -= (slide * n[free]).sum(1)[:, None] * n[free]
        p[free] += (.3 if step < steps - 1 else 0) * slide
        p[middle, 0], p[sole, 1] = 0, SOLE
    # Between the corners the faces are flat, inside of the round: they are pushed out until as much lies outside
    for _ in range(4):
        n, tn = turned(p, tris)
        n = facing()
        mids = p[tris].mean(1)
        on = np.isin(tris, free).any(1)
        off = np.zeros(len(tris))
        off[on] = ((np.mean([side.nearest(mids[on], tn[on]) for side in sides], 0) - mids[on]) * tn[on]).sum(1)
        total, count = np.zeros(len(p)), np.zeros(len(p))
        for i in range(3):
            np.add.at(total, tris[:, i], off)
            np.add.at(count, tris[:, i], 1)
        out = np.clip(total / np.maximum(count, 1), -.001, .004)
        p[free] += .5 * out[free][:, None] * n[free]
        p[middle, 0], p[sole, 1] = 0, SOLE
    return p


def r_dict(d):
    return {k: round(float(v), 4) for k, v in d.items()}


if __name__ == "__main__":
    for kind in sys.argv[1:] or SEEN:
        m = measure(kind)
        (BODIES / f"measures_{kind}.json").write_text(json.dumps(m, indent=1), "utf8")
        print(kind, m["marks"], m["hand"], m["foot"], m["head"]["nose"], m["head"]["ear"])
