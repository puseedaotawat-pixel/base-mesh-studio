"""Finished hair and outfits, fitted to a character: the shapes stay as they were made, their size, place and
colours come from the character's pictures.

    python ready.py --keep <id> <model>     a finished model of a character becomes one of ready/*.json

What is modelled anew from the pixels of every picture breaks in a new way with every picture. So hair and clothes
begin as the bare body does (mesh_base.py), with something whole. Three steps, the same for all of them:

    onto    from the body it was made for onto this one: along the limbs by the joints and marks, across by the
            sections of both bodies; what stands off the body stands off as far
    Match   what the pictures show and what the model shows are laid over each other, coarsely first, and the
            points go where their colours are; a smooth move, so that no facet is lost
    dyed    every piece takes the colour that the pictures have where it is seen

The one that explains the pictures best is taken, if it explains them well enough (`best`). Nothing here knows any
character. Lengths are metres in ready/*.json, else pixels of the front view with rows downwards, as in wear_trace.py.
"""
import json
import sys
from copy import copy
from pathlib import Path

import numpy as np

from hair_pixels import bilinear, grown, kmeans, nearest_surface
from pose import arm_share, down, hang, shoulder, triangles_of, worn_share
from sheet import feature, soft, unlike

FOLDER = Path(__file__).resolve().parent / "ready"
ROWS = "crown", "chin", "neck", "shoulder", "armpit", "waist", "crotch", "knee", "ankle", "sole"
STEP = .006             # between the sections of a body, in shares of its height
EVEN = .012             # so far a section is evened out with those beside it
TURNS = (.06, .045, .035)      # how smooth a move is, turn by turn, in shares of the height
SMOOTH = .012           # layers so close together move alike, in shares of the height
CLING = .005            # and is at most so much further off than it was: it stays thin
LEAST_OFF = .012       # what was so close to the body, in shares of the height, keeps its distance to it
FINE = {"wear": 500, "hair": 700}           # places of the grid to the figure's height
COARSE = .4             # so much fewer for the first look at all of them
SAME = .12              # a piece whose colour is more unlike the rest of its stuff has one of its own
LIGHT = 58              # a stuff is as light as this share of what is seen of it, so that its tilted facets shade it
PALETTE = 26            # so many colours a character is taken to have
SKINNY = .1             # what is less unlike the skin than this is of its colour
BARE = .2               # and skin in the shade, where nothing worn is over it, less than this
ALIKE = .16             # what is less unlike one of them than this is of that colour
OWN = .5                # how much a stuff prefers a colour like the one it was made in: over so much it halves
ALONE = .75             # a piece has a colour of its own if so much of it shows that
SMALL = .1              # a piece smaller than this share of the height moves as a whole
LIKE = .3               # a place is half explained if the model's colour there is so unlike the picture's
TRY = {"wear": .02, "hair": -.15}           # a finished thing is fitted if it explains so much of what the body leaves unexplained
GAIN = {"wear": .125, "hair": .1}           # and taken if it does so much of it then
COVER = .55             # and covers what every picture shows of it at least so well
THROUGH = .0025         # what lies so little under the skin of the body it was made for was meant to lie on it, in shares of the height
CLOSE = .02             # if one way round is so little better than the other, both are fitted before one is taken


# ------------------------------------------------------------------ the finished things

def keep(name, model, data, folder):
    """Writes a finished model to ready/<name>.json: the body it was made for, its marks, and what it wears."""
    from facet import Marks
    d, m = json.loads(Path(model).read_text("utf8")), Marks(data)
    k = data["height"] / (m.row("sole") - m.crown)
    rows = {r: round((m.row("sole") - (m.crown if r == "crown" else m.row(r))) * k, 5) for r in ROWS}
    own, used = d["objects"][0], {r for o in d["objects"][1:] for r in o["mesh"]["regions"]}
    points = lambda o: np.round(np.array(o["mesh"]["positions"]), 5).tolist()
    things = [{"name": "_".join(o["name"].split("_")[:1] + o["name"].split("_")[2:]) if o.get("worn") or o.get("bone") != "Head" else o["name"],
               **{n: o[n] for n in ("bone", "worn", "category") if n in o},
               "positions": points(o), "faces": o["mesh"]["faces"], "regions": o["mesh"]["regions"]} for o in d["objects"][1:]]
    body = Figure(np.array(own["mesh"]["positions"]).reshape(-1, 3), own["mesh"]["faces"], own["skin"]["cuts"], rows)
    for t in things:
        if t.get("bone") != "Head":
            t["share"] = np.round(worn_share(np.array(t["positions"]).reshape(-1, 3), triangles_of(t["faces"]), body.p, body.t, body.share), 4).tolist()
    out = {"style": data["style"], "rows": rows, "cuts": own["skin"]["cuts"], "body": {"positions": points(own), "faces": own["mesh"]["faces"]},
           "regions": [r for r in d["regions"] if r["id"] in used], "things": things}
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(out, separators=(",", ":")), "utf8")


class Ready:
    """One of ready/*.json. `hair`, `wear`: its things of either kind."""
    def __init__(self, path):
        d = json.loads(Path(path).read_text("utf8"))
        self.name, self.rows, self.regions = Path(path).stem, d["rows"], {r["id"]: r for r in d["regions"]}
        self.body = Figure(np.array(d["body"]["positions"]).reshape(-1, 3), d["body"]["faces"], d["cuts"], d["rows"])
        things = [Thing(o) for o in d["things"]]
        self.hair, self.wear = ([t for t in things if (t.bone == "Head") == h] for h in (True, False))


class Thing:
    """An object of a finished model: points, triangles, the region of each and the piece it belongs to."""
    def __init__(self, o):
        self.name, self.bone = o["name"], o.get("bone")
        self.more = {n: o[n] for n in ("bone", "worn", "category") if n in o}
        self.p, self.t = np.array(o["positions"]).reshape(-1, 3), triangles_of(o["faces"])
        self.regions = [r for f, r in zip(o["faces"], o["regions"]) for _ in range(len(f) - 2)]
        root = np.arange(len(self.p))
        while True:
            low, new = root[self.t].min(1), root.copy()
            for i in range(3):
                np.minimum.at(new, self.t[:, i], low)
            new = new[new]
            if (new == root).all():
                break
            root = new
        self.piece = root[self.t[:, 0]]
        self.share = np.zeros(len(self.p)) if self.bone else np.array(o["share"])


# ------------------------------------------------------------------ from body to body

class Figure:
    """A level body cut into sections, by height for the trunk and the legs, by length for the arms."""
    def __init__(self, p, faces, cuts, rows):
        self.p, self.t = p, triangles_of(faces)
        joints = {c["joint"]: np.array(c["points"]) for c in cuts}
        self.joint = shoulder({"skin": {"cuts": cuts}}, 1)
        self.share = arm_share(p, self.joint)
        self.tall, self.rows = np.ptp(p[:, 1]), np.array(sorted(rows.values()))
        self.long = np.array([0, *(joints[f"{j}.L"][0][0] for j in ("Shoulder", "Elbow", "Wrist")), np.abs(p[:, 0]).max()])
        a = np.linspace(0, 1, 6)
        w = np.array([(1 - x - y, x, y) for x in a for y in a if x + y <= 1.0001])
        q = (p[self.t][:, None] * w[None, :, :, None]).sum(2).reshape(-1, 3)
        arm = (self.share[self.t][:, None] * w[None]).sum(2).ravel()
        x, y, z = np.abs(q[:, 0]), q[:, 1], q[:, 2]
        ear = (y > rows["chin"]) & (x > 1.02 * np.percentile(x[(y > rows["chin"]) & (y < rows["chin"] + .25 * (rows["crown"] - rows["chin"]))], 99) * 1.12)
        on = (arm < .35) & ~ear
        self.at = np.arange(0, self.tall + STEP * self.tall, STEP * self.tall)
        leg = np.where(y < rows["crotch"] - .01 * self.tall, x, 0)
        self.trunk = np.stack([self.sections(y[on], leg[on], self.at, 0), self.sections(y[on], x[on], self.at, 1),
                               self.sections(y[on], z[on], self.at, 0), self.sections(y[on], z[on], self.at, 1)], 1)
        self.ankle = rows["ankle"]
        foot = (y < self.ankle) & (arm < .35)
        self.foot = np.array([[v[foot].min(), v[foot].max()] for v in (x, y, z)])
        on = arm > .65
        self.along = np.linspace(self.long[1], self.long[-1], 60)
        self.arm = np.stack([self.sections(x[on], v[on], self.along, i) for v in (y, z) for i in (0, 1)], 1)

    def footed(self, p):
        """How much points belong to a foot: 1 up to the ankle, 0 a little above it."""
        return np.clip((1.7 * self.ankle - p[:, 1]) / (.7 * self.ankle), 0, 1)

    def sections(self, at, v, places, most):
        """The least (most = 0) or the greatest of the values v near every place, evened out."""
        step = places[1] - places[0]
        i, out = np.clip(np.round((at - places[0]) / step).astype(int), 0, len(places) - 1), np.full(len(places), np.nan)
        for k in np.unique(i):
            out[k] = v[i == k].max() if most else v[i == k].min()
        ok = np.isfinite(out)
        out = np.interp(places, places[ok], out[ok])
        g = np.exp(-.5 * (np.arange(-6, 7) * step / (EVEN * self.tall)) ** 2)
        return np.convolve(np.pad(out, 6, "edge"), g / g.sum(), "valid")


def between(v, a0, a1, b0, b1, size):
    """What lies between a0 and a1 goes between b0 and b1; what is outside stays as far outside, times `size`."""
    t = np.clip((v - a0) / np.maximum(a1 - a0, 1e-6), 0, 1)
    return b0 + t * (b1 - b0) + size * (np.minimum(v - a0, 0) + np.maximum(v - a1, 0))


def onto(a, b, p, share):
    """Points p on the figure a -> where they are on b. share: how much each belongs to an arm."""
    size, side, x = b.tall / a.tall, np.where(p[:, 0] < 0, -1, 1), np.abs(p[:, 0])
    read = lambda f, table, places, v: np.stack([np.interp(v, places, c) for c in table.T], 1)
    y = np.interp(p[:, 1], a.rows, b.rows) + size * (np.maximum(p[:, 1] - a.rows[-1], 0) + np.minimum(p[:, 1] - a.rows[0], 0))
    s, d = read(a, a.trunk, a.at, p[:, 1]), read(b, b.trunk, b.at, y)
    inner = np.where(s[:, 0] > 1e-4, x / np.maximum(s[:, 0], 1e-6) * d[:, 0], 0)           # between the legs
    u = np.where(x < s[:, 0], inner, between(x, s[:, 0], s[:, 1], d[:, 0], d[:, 1], size))
    body = np.stack([side * u, y, between(p[:, 2], s[:, 2], s[:, 3], d[:, 2], d[:, 3], size)], 1)
    # A foot is one block: its sections are too unlike each other from one height to the next
    foot = np.stack([between(v, *a.foot[i], *b.foot[i], size) for i, v in enumerate((x, p[:, 1], p[:, 2]))], 1) * np.stack([side, 0 * x + 1, 0 * x + 1], 1)
    low = a.footed(p)[:, None]
    body = (1 - low) * body + low * foot
    u = np.interp(x, a.long, b.long) + size * np.maximum(x - a.long[-1], 0)
    s, d = read(a, a.arm, a.along, x), read(b, b.arm, b.along, u)
    arm = np.stack([side * u, between(p[:, 1], s[:, 0], s[:, 1], d[:, 0], d[:, 1], size), between(p[:, 2], s[:, 2], s[:, 3], d[:, 2], d[:, 3], size)], 1)
    t = share[:, None]
    return (1 - t) * body + t * arm


# ------------------------------------------------------------------ clear of the body

def corners_normals(p, t):
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    out = np.zeros_like(p)
    for i in range(3):
        np.add.at(out, t[:, i], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def off(q, p, t, n, some=16):
    """How far the points q are outside a body (less than 0: inside), and the way out there. n: of its corners."""
    c, far, way = p[t].mean(1), np.empty(len(q)), np.empty_like(q)
    for part in np.array_split(np.arange(len(q)), len(q) // 2000 + 1):
        d = (q[part] ** 2).sum(1)[:, None] + (c ** 2).sum(1) - 2 * q[part] @ c.T
        near_ = np.argpartition(d, some, 1)[:, :some]
        a, b, e = (p[t[near_, i]] for i in range(3))
        x = q[part][:, None]
        m = np.cross(b - a, e - a)
        m2 = np.maximum((m * m).sum(-1), 1e-18)
        u, v = (np.cross(e - a, x - a) * -m).sum(-1) / m2, (np.cross(b - a, x - a) * m).sum(-1) / m2
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        w = np.where(inside[..., None], np.stack([1 - u - v, u, v], -1), 0)
        best = np.where(inside, ((x - (w[..., :1] * a + w[..., 1:2] * b + w[..., 2:] * e)) ** 2).sum(-1), 1e9)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            g, h = (a, b, e)[i], (a, b, e)[j]
            k = np.clip(((x - g) * (h - g)).sum(-1) / np.maximum(((h - g) ** 2).sum(-1), 1e-18), 0, 1)
            z = ((x - g - k[..., None] * (h - g)) ** 2).sum(-1)
            more = z < best
            best = np.where(more, z, best)
            new = np.zeros((*k.shape, 3))
            new[..., i], new[..., j] = 1 - k, k
            w = np.where(more[..., None], new, w)
        i = best.argmin(1)
        r = np.arange(len(part))
        f, w = t[near_[r, i]], w[r, i][..., None]
        way[part] = (n[f] * w).sum(1)
        far[part] = np.sqrt(best[r, i]) * np.sign(((q[part] - (p[f] * w).sum(1)) * way[part]).sum(1))
    return far, way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)


def covered(q, way, p, t, far):
    """At which of the points q the triangles are met on the way out, nearer than that."""
    way = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
    a, u, v = p[t[:, 0]], p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
    out = np.zeros(len(q), bool)
    for i, (x, w) in enumerate(zip(q, way)):
        h, s = np.cross(w, v), x - a
        d = (u * h).sum(1)
        d = np.where(np.abs(d) < 1e-15, np.inf, d)
        g = np.cross(s, u)
        m, n, k = (s * h).sum(1) / d, (g @ w) / d, (v * g).sum(1) / d
        out[i] = ((m >= 0) & (n >= 0) & (m + n <= 1) & (k > -1e-6) & (k < far)).any()
    return out


class Clear:
    """Keeps things as far off the body as they were off the one they were made for, close to it."""
    W = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3, 1 / 3, 1 / 3)])

    def __init__(self, things, a, b, rows=None):
        """things: [Thing] on the figure a; b: the one they go on."""
        first = np.cumsum([0] + [len(o.p) for o in things])
        p, t = np.concatenate([o.p for o in things]), np.concatenate([o.t + k for o, k in zip(things, first)])
        self.t, self.b, self.n = t, b, corners_normals(b.p, b.t)
        far = off(self.samples(p), a.p, a.t, corners_normals(a.p, a.t))[0] * b.tall / a.tall
        self.want = np.where(far > -THROUGH * b.tall, np.clip(far * .9, .0006 * b.tall, .9 * LEAST_OFF * b.tall), -9)
        self.most = np.where((far > 0) & (far < LEAST_OFF * b.tall), far + CLING * b.tall, 9)

    def samples(self, p):
        return (p[self.t][:, None] * self.W[None, :, :, None]).sum(2).reshape(-1, 3)

    def __call__(self, p):
        """The points moved: first all layers together, so that none comes through another, then what is still inside."""
        move, r = self.pushed(p, True) - p, SMOOTH * self.b.tall
        out = np.empty_like(p)
        for part in np.array_split(np.arange(len(p)), len(p) // 1000 + 1):
            k = np.exp(-.5 * ((p[part][:, None] - p[None]) ** 2).sum(2) / r ** 2)
            out[part] = k @ move / k.sum(1, keepdims=True)
        return self.pushed(p + out, False)

    def pushed(self, p, cling, turns=5):
        f = np.repeat(np.arange(len(self.t)), len(self.W))
        w = np.tile(self.W, (len(self.t), 1))
        look = np.nonzero(self.want > 0)[0]
        for _ in range(turns):
            lack, way = np.zeros(len(f)), np.zeros((len(f), 3))
            far, way[look] = off(self.samples(p)[look], self.b.p, self.b.t, self.n)
            lack[look] = np.maximum(self.want[look] - far, 0) + cling * np.minimum(self.most[look] - far, 0)
            lack = np.clip(lack, -.03 * self.b.tall, .05 * self.b.tall)
            i = np.nonzero(np.abs(lack) > 1e-5)[0]
            if not len(i):
                break
            hit = np.zeros(len(p), bool)            # only where something moves is it looked again
            hit[self.t[np.unique(f[i])]] = True
            look = np.nonzero((self.want > 0) & hit[self.t].any(1)[f])[0]
            total, much = np.zeros_like(p), np.zeros(len(p))
            for c in range(3):
                g = w[i, c] * np.abs(lack[i])
                np.add.at(total, self.t[f[i], c], (g * lack[i])[:, None] * way[i])
                np.add.at(much, self.t[f[i], c], g)
            p = p + total / np.maximum(much, 1e-9)[:, None]
        return p


# ------------------------------------------------------------------ over the pictures

class Pose:
    """The level model, in metres, as the pictures show it: in pixels, rows downwards, the arms as they hang there."""
    def __init__(self, project, marks, height, sole):
        self.k, self.sole = height / (marks.row("sole") - marks.crown), sole
        self.joint, self.foot = shoulder(project["objects"][0], 1 / self.k), marks.row("sole")
        self.marks = [marks.at(n) for n in ("shoulder", "elbow", "wrist")]

    def down(self, p, share):
        q = hang(p / self.k, share, self.joint, self.marks, self.foot)
        return np.stack([q[:, 0], self.sole - q[:, 1], q[:, 2]], 1)

    def up(self, move, p, share):
        """What a move in the pictures is on the level model at the points p."""
        turn = [down(m, self.foot, self.joint)[0] for m in (self.marks[:2], self.marks[1:])]
        far, x = np.linalg.norm(self.marks[1] - self.marks[0]), p[:, 0] / self.k
        past = np.clip((np.abs(x) - self.joint[0] - far + 8) / 16, 0, 1)[:, None, None]
        t, side = share[:, None, None], np.where(x < 0, -1, 1)
        m = (1 - t) * np.eye(2) + t * ((1 - past) * turn[0] + past * turn[1])
        v = np.linalg.solve(m, np.stack([move[:, 0] * side, -move[:, 1]], 1)[..., None])[..., 0]
        return np.stack([v[:, 0] * side, v[:, 1], move[:, 2]], 1) * self.k


class Sight:
    """One picture on a grid of its own: `want`, what it shows in numbers, and `use`, where that tells anything."""
    def __init__(self, view, want, use, box, fine):
        """box: across from, to, rows from, to; fine: places of the grid to a pixel of the front view."""
        self.name, self.sign, self.zero, self.k = view["name"], view["sign"], view["zero"], view["k"]
        self.box, self.fine = box, fine
        self.shape = int((box[3] - box[2]) * fine), int((box[1] - box[0]) * fine)
        y, x = np.mgrid[:self.shape[0], :self.shape[1]] + .5
        row, col = (y / fine + box[2]) / self.k - .5, ((x / fine + box[0]) * self.sign + self.zero) / self.k - .5
        inside = (col > 0) & (col < view["on"].shape[1] - 1) & (row > 0) & (row < view["on"].shape[0] - 1)
        less = max(.3, .5 / (fine * self.k))
        take = lambda a: bilinear(soft(a.astype(float), less), row, col)
        self.want, self.use = take(want) * inside[..., None], (take(use) > .5) | ~inside
        self.pic, self.on = take(view["a"]), (take(view["on"]) > .5) & inside

    def place(self, p):
        """Points of the model: column and row on the grid, and how near."""
        across, near_ = (p[:, 2], None) if self.name == "side" else (p[:, 0], p[:, 2] * (-1 if self.name == "back" else 1))
        return (across - self.box[0]) * self.fine, (p[:, 1] - self.box[2]) * self.fine, near_

    def shown(self, p, t, shows):
        """(how near, which triangle) for every place. shows: the side of the body, -1 or 1, the side view is taken from."""
        c, r, near_ = self.place(p)
        return nearest_surface(c, r, p[:, 0] * shows if near_ is None else near_, t, self.shape, True)


def moved(have, want, use, s):
    """How far (across, down) what is in `have` lies from where `want` has it, for every place, and how surely.
    s: how far round a place that is judged."""
    f = max(1, int(s / 5))
    have, want, use = have[::f, ::f], want[::f, ::f], use[::f, ::f].astype(float)
    s = s / f
    a, b = (soft(v, max(.6, .35 * s)) for v in (have, want))
    h, w = use.shape
    y, x = np.mgrid[:h, :w].astype(float)
    u = np.zeros((h, w, 2))
    for _ in range(4):
        c = bilinear(b, y + u[..., 1], x + u[..., 0])
        gy, gx = (np.gradient(a, axis=i) * .5 + np.gradient(c, axis=i) * .5 for i in (0, 1))
        e = a - c
        e *= np.minimum(1, .8 / np.maximum(np.linalg.norm(e, axis=2, keepdims=True), 1e-6))
        many = lambda q: soft(q * use, .8 * s)
        xx, yy, xy, ex, ey = (many(q.sum(2)) for q in (gx * gx, gy * gy, gx * gy, gx * e, gy * e))
        l = .02 / s ** 2
        d = (xx + l) * (yy + l) - xy * xy
        step = np.stack([(yy + l) * ex - xy * ey, (xx + l) * ey - xy * ex], 2) / d[..., None]
        size = np.linalg.norm(step, axis=2, keepdims=True)
        u += step * np.minimum(1, .7 * s / np.maximum(size, 1e-9))
        u = soft(u, .5 * s)
    sure = np.stack([xx / (xx + l), yy / (yy + l)], 2) * (use[..., None] > .5)
    return u * f, sure, f


class Match:
    """Things laid over the pictures: see the head of this file."""
    def __init__(self, sights, pose, body, things, tall, shows):
        """body: (points as posed, triangles, what each triangle looks like in numbers); things: [(points, level;
        triangles; share)]."""
        self.sights, self.pose, self.body, self.tall, self.shows = sights, pose, body, tall, shows
        first = np.cumsum([0] + [len(p) for p, _, _ in things])
        self.first, self.t = first, np.concatenate([t + k for (_, t, _), k in zip(things, first)])
        self.p, self.share = np.concatenate([p for p, _, _ in things]), np.concatenate([s for _, _, s in things])
        self.q, self.small, self.still = pose.down(self.p, self.share), [], np.zeros(len(self.p))

    def put(self, p):
        self.p, self.q = p, self.pose.down(p, self.share)

    def seen(self):
        """For every picture: how near, and which triangle, those of the body after the things' own; -1: none."""
        p, t = np.concatenate([self.q, self.body[0]]), np.concatenate([self.t, self.body[1] + len(self.q)])
        return [s.shown(p, t, self.shows) for s in self.sights]

    def turn(self, looks, s):
        """One move of all points. looks: what every triangle of the things looks like in numbers."""
        looks, p = np.concatenate([looks, self.body[2]]), self.q
        n, total, weight = len(p), np.zeros((len(p), 3)), np.zeros((len(p), 3))
        at, mark, move, sure, side = [], [], [], [], []
        for sight, (near_, who) in zip(self.sights, self.seen()):
            have = np.where(who[..., None] >= 0, looks[who], 0.)
            u, ok, f = moved(have, sight.want, sight.use, s * self.tall * sight.fine)
            c, r, d = sight.place(p)
            d = p[:, 0] * self.shows if d is None else d
            i, j = np.round(r).astype(int), np.round(c).astype(int)
            inside = (i > 1) & (j > 1) & (i < len(who) - 2) & (j < who.shape[1] - 2)
            i, j = np.clip(i, 1, len(who) - 2), np.clip(j, 1, who.shape[1] - 2)
            front = np.min([near_[i + a, j + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
            inside &= d > front - .008 * self.tall
            v = bilinear(np.concatenate([u, ok], 2), (r - .5) / f, (c - .5) / f)
            m, w = np.zeros((n, 3)), np.zeros((n, 3))
            axis = 2 if sight.name == "side" else 0
            m[:, axis], m[:, 1] = v[:, 0] / sight.fine, v[:, 1] / sight.fine
            w[:, axis], w[:, 1] = v[:, 2] * inside, v[:, 3] * inside
            at.append(p), move.append(m), sure.append(w), side.append(np.full(n, sight.name == "side"))
        at, move, sure, side = (np.concatenate(v) for v in (at, move, sure, side))
        keep_ = sure.max(1) > .02
        at, move, sure, side = at[keep_], move[keep_], sure[keep_], side[keep_]
        r = s * self.tall
        # What lies close together is taken as one
        cell = np.floor(at / (.4 * r)).astype(int) * 2
        cell[:, 0] += side
        _, cell = np.unique(cell, axis=0, return_inverse=True)
        add = lambda v: np.stack([np.bincount(cell.ravel(), c) for c in v.T], 1)
        many = add(np.ones((len(at), 1)))
        at, side, move, sure = add(at) / many, add(side[:, None]) / many, add(move * sure), add(sure)
        far = lambda a, b: np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1) - 2 * a @ b.T, 0)
        k = np.exp(-.5 * far(p, at) / r ** 2)
        k = np.maximum(k, .25 * side[:, 0] * np.exp(-.5 * far(p * (-1, 1, 1), at) / r ** 2))        # the far side as the near one
        out = (k @ move) / (k @ sure + 1)
        for i in self.small:
            out[i] = out[i].mean(0)
        self.put(self.p + self.pose.up(out, self.p, self.share) * (1 - self.still)[:, None])



# ------------------------------------------------------------------ all of it

def mirrored(things):
    out = []
    for o in things:
        o = copy(o)
        o.p, o.t = o.p * (-1, 1, 1), o.t[:, ::-1]
        out.append(o)
    return out


class Worn:
    """A finished hairstyle or outfit on a character. `views`: how much of every picture it explains, 0 to 1."""
    def __init__(self, scene, ready, kind, mirror):
        self.scene, self.ready, self.kind = scene, ready, kind
        self.name = ready.name + (" mirrored" if mirror else "")
        things = self.things = (mirrored if mirror else list)(getattr(ready, kind))
        a, b = ready.body, scene.figure
        self.clear = Clear(things, a, b)
        p = np.concatenate([onto(a, b, o.p, o.share) for o in things])
        first = np.cumsum([len(o.p) for o in things])[:-1]
        self.match = Match(scene.coarse[kind], scene.pose, (scene.body, b.t, scene.looks[kind]),
                           [(q, o.t, o.share) for q, o in zip(np.split(p, first), things)], scene.tall, scene.shows)
        if kind == "wear":      # shoes stay as they are on the feet: these stand another way in every picture
            self.match.still = b.footed(p)
        for o, k in zip(things, self.match.first):
            for q in np.unique(o.piece):
                i = np.unique(o.t[o.piece == q])
                if np.linalg.norm(np.ptp(o.p[i], 0)) < SMALL * a.tall:
                    self.match.small.append(i + k)
        self.stuffs, self.twin = list(dict.fromkeys(r for o in things for r in o.regions)), self.twins()
        self.stuff = np.array([self.stuffs.index(r) for o in things for r in o.regions])
        self.stuff_hair = np.array([r.startswith("hair") and r != "hair_band" for r in self.stuffs])
        self.dye()

    def fitted(self):
        self.match.sights = self.scene.sights[self.kind]
        self.match.put(self.clear(self.match.p))
        self.dye()
        for s in TURNS:
            self.match.turn(self.look()[self.of], s)
            self.dye()
        self.match.put(self.clear(self.match.p))
        self.dye(self.kind == "wear")
        return self

    def look(self):
        return self.scene.look(self.colour, self.is_hair, self.kind)

    def dye(self, apart=False):
        """The colour of every stuff, and how much of the pictures is explained. apart: pieces that are plainly of
        another colour than the rest of their stuff get one of their own."""
        n, seen = len(self.match.t), self.match.seen()
        own = np.array([rgb(self.ready.regions[r]["color"]) for r in self.stuffs], float)
        colour, count = self.colours(seen, self.stuff, own, self.stuff_hair)
        for i, r in enumerate(self.stuffs):         # the lighter and darker parts of a stuff stay so much lighter and darker
            base, _, more = r.rpartition("_")
            if base in self.stuffs and (more in ("shade", "light") or self.kind == "hair" and more == "dark"):
                j = self.stuffs.index(base)
                if count[j]:
                    colour[i], count[i] = np.clip(colour[j] * own[i].sum() / max(own[j].sum(), 24), 0, 255), 1
        known = np.nonzero(count)[0]
        for i in np.nonzero(count == 0)[0]:         # what no picture shows: as it was beside the stuff most like it
            far = np.linalg.norm(feature(own[known]) - feature(own[i]), axis=1)
            near_ = len(known) and far.min() < OWN
            j = known[far.argmin()] if near_ else i
            colour[i] = np.clip(colour[j] * own[i].sum() / max(own[j].sum(), 24), 0, 255) if near_ else own[i]
        self.keys, self.of, self.colour, self.is_hair = list(self.stuffs), self.stuff, colour, self.stuff_hair
        if apart:
            pairs, of = np.unique(np.stack([self.stuff, self.twin], 1), axis=0, return_inverse=True)
            alone, many = self.colours(seen, of.ravel(), own[pairs[:, 0]], self.stuff_hair[pairs[:, 0]], ALONE)
            new = (many > 150) & (np.linalg.norm(feature(np.nan_to_num(alone)) - feature(colour[pairs[:, 0]]), axis=1) > SAME)
            if new.any():
                at = np.where(new, len(own) + np.cumsum(new) - 1, pairs[:, 0])
                self.keys += [f"{self.stuffs[pairs[i, 0]]}_{k + 2}" for k, i in enumerate(np.nonzero(new)[0])]
                self.of, self.colour = at[of.ravel()], np.concatenate([colour, alone[new]])
                self.is_hair = np.concatenate([self.stuff_hair, self.stuff_hair[pairs[new, 0]]])
        self.views = explained(self.match.sights, seen, np.concatenate([self.look()[self.of], self.match.body[2]]))

    def colours(self, seen, of, own, hair, least=0.):
        """(the colours of some kinds, of how many places they were read: 0 where they are not known). of: the kind of
        every triangle; own: the colours they were made in; hair: which kinds are hair; least: so much of a kind has to
        have the colour. A kind takes that colour of the character which is found on it and less so round it: a narrow
        strap that lies a little beside its place would else get the skin's."""
        n, count = len(self.match.t), len(own)
        tones = self.scene.palette[self.kind]
        kinds_, wide = np.zeros((count, len(tones))), np.zeros((count, len(tones)))
        found, whole = [[] for _ in range(count)], [[] for _ in range(count)]
        for s, (_, who) in zip(self.match.sights, seen):
            g = np.where((who >= 0) & (who < n), of[np.clip(who, 0, n - 1)], -1)
            ok = s.tone >= 0
            for i in np.unique(g[g >= 0]):
                m = g == i
                if hair[i]:             # what is hair in the pictures is known: its colour is read there
                    m = m & (s.want[..., 4] > .5)
                    whole[i].append(s.pic[m])
                    continue
                if not (m & ok).any():
                    continue
                y, x = np.nonzero(m)
                r = max(3, int(.02 * self.scene.tall * s.fine))
                box = np.s_[max(y.min() - r, 0):y.max() + r + 1, max(x.min() - r, 0):x.max() + r + 1]
                m_, ok_, tone_, pic = m[box], ok[box], s.tone[box], s.pic[box]
                near_ = grown(m_, r) & ok_
                kinds_[i] += np.bincount(tone_[m_ & ok_], minlength=len(tones))
                wide[i] += np.bincount(tone_[near_], minlength=len(tones))
                found[i].append((tone_[m_ & ok_], pic[m_ & ok_]))
        out, many = np.full((count, 3), np.nan), np.zeros(count)
        for i in range(count):
            if hair[i] and sum(map(len, whole[i])) >= 12:
                out[i], many[i] = middle(np.concatenate(whole[i])), sum(map(len, whole[i]))
                continue
            total = kinds_[i].sum()
            if total < 12:
                continue
            share, round_ = kinds_[i] / total, wide[i] / wide[i].sum()
            like = .5 ** (np.linalg.norm(feature(tones) - feature(own[i]), axis=1) / OWN)
            fits = share * np.sqrt(share / np.maximum(round_, .02)) * like
            if not hair[i]:                 # nothing worn is taken for skin while it can be something else
                large = total > max((.06 * self.scene.tall * s.fine) ** 2 for s in self.match.sights) and share.max() > .9
                skin = skinlike(tones, self.scene.shades)
                fits = np.where(large | (skin >= BARE), fits, np.where(skin < SKINNY, 0, .1 * fits))
            k = int(fits.argmax())
            if share[k] < max(least, .1) or fits[k] == 0:
                continue
            c = np.concatenate([p[t == k] for t, p in found[i]])
            out[i], many[i] = middle(c), len(c)
        return out, many

    def twins(self):
        """The number of the piece every triangle belongs to; a piece and its mirror image have one."""
        out, places = [], []
        for o in self.things:
            for r in np.unique(o.piece):
                p, k = o.p[o.t[o.piece == r]].mean((0, 1)), (o.piece == r).sum()
                same = [i for i, (q, m) in enumerate(places) if m == k and np.linalg.norm(q * (-1, 1, 1) - p) < .01]
                places.append((p, k))
                out.append((o, r, same[0] if same else len(places) - 1))
        num = {(id(o), r): i for o, r, i in out}
        return np.array([num[id(o), r] for o in self.things for r in o.piece])

    def objects(self, first, model, prefix, own=()):
        """What LowPoly Studio reads: (its regions, its objects). first: the number of the first of them; model: what
        the hairstyle or the outfit is called; prefix: of the regions' names; own: stuffs that keep theirs."""
        name = lambda r: r if r in own else prefix + r
        regions = [{"id": name(r), "name": ("Hair." if self.kind == "hair" else "Clothes.") + r.replace("_", " ").title().replace(" ", ""),
                    "color": "#%02x%02x%02x" % tuple(int(round(x)) for x in c), "tintable": bool(h)} for r, c, h in zip(self.keys, self.colour, self.is_hair)]
        out, at = [], 0
        for i, (o, p) in enumerate(zip(self.things, np.split(self.match.p, self.match.first[1:-1]))):
            slot, _, rest = o.name.partition("_")
            faces = o.t.tolist()
            out.append({"id": first + i, "name": o.name if self.kind == "hair" else "_".join(filter(None, (slot, model, rest))), "color": "#cccccc", **o.more,
                        "position": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1],
                        "mesh": {"positions": np.round(p, 6).ravel().tolist(), "faces": faces,
                                 "regions": [name(self.keys[k]) for k in self.of[at:at + len(faces)]]}})
            at += len(faces)
        return regions, out

    def overlap(self):
        """How well it covers what the pictures show, for every view: what both have as a share of what either has."""
        out, n = {}, len(self.match.t)
        for s, (_, who) in zip(self.match.sights, self.match.seen()):
            if self.kind == "hair":
                have, want = (who >= 0) & (who < n) & self.is_hair[self.of[np.clip(who, 0, n - 1)]], s.want[..., 4] > .5
            else:
                have, want = who >= 0, s.on
            out[s.name] = round(float((have & want & s.use).sum() / max(((have | want) & s.use).sum(), 1)), 3)
        return out

    def bare(self):
        """Which triangles of the body the pictures show bare: skin is seen on them and nothing worn. One that no picture
        shows, behind the hair or an arm, is as those beside it if nothing worn lies over it."""
        n, count = len(self.match.t), len(self.match.body[1])
        skin, all_ = np.zeros(count), np.zeros(count)
        light = skinlike(self.scene.palette[self.kind], self.scene.shades) < BARE
        for s, (_, who) in zip(self.match.sights, self.match.seen()):
            on = (who >= n) & s.use & (s.tone >= 0)
            all_ += np.bincount(who[on] - n, minlength=count)
            skin += np.bincount(who[on] - n, light[s.tone[on]], count)
        known, bare = all_ > 0, (all_ > 0) & (skin > .5 * all_)
        b = self.scene.figure
        p, t = b.p, b.t
        open_ = np.nonzero(~known)[0]
        way = np.cross(p[t[open_, 1]] - p[t[open_, 0]], p[t[open_, 2]] - p[t[open_, 0]])
        open_ = open_[~covered(p[t[open_]].mean(1), way, self.match.p, self.match.t, .1 * b.tall)]
        _, corner = np.unique(np.round(p, 3), axis=0, return_inverse=True)
        corner = corner.ravel()[t]
        for _ in range(12):
            yes, no = np.zeros(corner.max() + 1), np.zeros(corner.max() + 1)
            np.add.at(yes, corner[known & bare], 1)
            np.add.at(no, corner[known & ~bare], 1)
            a, b = yes[corner[open_]].sum(1), no[corner[open_]].sum(1)
            new = a + b > 0
            if not new.any():
                break
            bare[open_[new]], known[open_[new]] = (a > b)[new], True
            open_ = open_[~new]
        return bare


class Scene:
    """A character and its pictures, for things to be fitted to."""
    def __init__(self, known, project, marks, height, sole, shades, flipped, clothes=None):
        """known: what hair_mask.Masks.known() gives; clothes: the views without the hair (wear_trace.Eyes), or None."""
        own = project["objects"][0]
        k = height / (marks.row("sole") - marks.crown)
        rows = {r: (marks.row("sole") - (marks.crown if r == "crown" else marks.row(r))) * k for r in ROWS}
        self.figure = b = Figure(np.array(own["mesh"]["positions"]).reshape(-1, 3), own["mesh"]["faces"], own["skin"]["cuts"], rows)
        self.pose, self.shows, self.shades = Pose(project, marks, height, sole), 1 if flipped else -1, np.asarray(shades, float)
        self.body = self.pose.down(b.p, b.share)
        tall = self.tall = sole - known["rows"]["crown"]
        skin, self.sights, self.coarse, self.looks, self.palette = np.median(self.shades, 0)[None], {}, {}, {}, {}
        kind = "wear" if clothes else "hair"
        add = lambda *a: [out.append(Sight(*a, FINE[kind] * k / tall)) for out, k in ((self.sights[kind], 1), (self.coarse[kind], COARSE))]
        self.sights[kind], self.coarse[kind] = [], []
        high = self.body[b.t, 1].mean(1) < known["chin"]
        if clothes:
            wide = np.abs(self.body[:, 0]).max() + .05 * tall
            for n, v in clothes.views.items():
                add({**v, "name": n}, self.look(v["a"], None, "wear") * v["on"][..., None], ~v["hair"],
                    (*((-.3 * tall, .3 * tall) if n == "side" else (-wide, wide)), known["chin"], sole + .02 * tall))
            self.toned(kind)
            self.looks["wear"] = np.repeat(self.look(skin, None, "wear"), len(b.t), 0)
        else:
            views, u = known["views"], known["u"]
            hair = [v["mask"] | v["line"] for v in views]
            low = max([known["chin"]] + [(np.nonzero(m.any(1))[0].max() + 1) * v["k"] for m, v in zip(hair, views) if m.any()]) + .3 * u
            wide = max([1.5 * u] + [np.abs((np.nonzero(m.any(0))[0] + .5) * v["k"] - v["zero"]).max() for m, v in zip(hair, views) if m.any()]) + .5 * u
            for m, v in zip(hair, views):
                high_ = (np.arange(len(m)) + .5)[:, None] * v["k"] < known["chin"]
                want = self.look(v["a"], m, "hair") * (v["on"] & (high_ | m))[..., None]
                add(v, want, ~v["cover"], (-wide, wide, known["rows"]["crown"] - 1.2 * u, low))
            self.toned(kind)
            self.looks["hair"] = self.look(skin, np.zeros(1), "hair") * high[:, None]

    def toned(self, kind):
        """The colours a character has, from places where they do not change, and which of them every place shows."""
        every, flat = [], []
        for s in self.sights[kind]:
            f = feature(s.pic)
            change = sum(np.abs(np.roll(f, d, a) - f).sum(2) for a in (0, 1) for d in (-1, 1))
            on = s.on & (s.use if kind == "wear" else True)
            every.append(f[on & (change < np.percentile(change[on], 60))])
        f = np.concatenate(every)
        f = f[::max(1, len(f) // 6000)]
        c, share, _ = kmeans(f, PALETTE)
        c = c[share > .0008]
        back = np.exp(c[:, 2] / .55) * 128          # from sheet.feature to colours
        r, b = np.exp(c[:, 0] / 2.2), np.exp(c[:, 1] / 1.6)
        g = 3 * back / (r + 1 + b)
        self.palette[kind] = np.clip(np.stack([r * g, g, b * g], 1) - 4, 0, 255)
        for s in self.sights[kind] + self.coarse[kind]:
            d = np.linalg.norm(feature(s.pic)[:, :, None] - c, axis=3)
            s.tone = np.where((d.min(2) < ALIKE) & s.on & (s.use if kind == "wear" else True), d.argmin(2), -1)

    def look(self, colours, hair, kind):
        """Colours as numbers that can be compared: see sheet.feature; whether there is anything; for hair, whether it is that."""
        c = [feature(colours) * (1 if kind == "wear" else .5), np.ones((*np.shape(colours)[:-1], 1))]
        return np.concatenate(c + ([np.asarray(hair, float)[..., None]] if kind == "hair" else []), -1)

    def gain(self, w, sights):
        """How much of what the body leaves unexplained in the pictures a finished thing explains; the body has every
        part in the colour that suits it best."""
        plain = self.plain(w.kind, sights)
        return (np.mean(list(w.views.values())) - plain) / (1 - plain)

    def plain(self, kind, sights):
        """How much of the pictures the body explains by itself."""
        b, tones = self.figure, self.palette[kind]
        middle = b.p[b.t].mean(1)
        arm = b.share[b.t].mean(1) > .5
        zone = np.where(arm, 100 + np.searchsorted(b.long[1:4], np.abs(middle[:, 0])), np.searchsorted(b.rows, middle[:, 1]))
        looks = self.look(tones, np.zeros(len(tones)), kind)
        if kind == "hair":              # every triangle of the head by itself: hair, or not
            zone, looks = np.arange(len(b.t)), np.concatenate([looks, self.look(tones, np.ones(len(tones)), kind), self.looks[kind][-1:] * 0])
        _, zone = np.unique(zone, return_inverse=True)
        seen = [s.shown(self.body, b.t, self.shows) for s in sights]
        total = np.zeros((zone.max() + 1, len(looks)))
        for s, (_, who) in zip(sights, seen):
            on = (who >= 0) & s.use
            np.add.at(total, zone[who[on]], 1 / (1 + (np.linalg.norm(s.want[on][:, None] - looks[None], axis=2) / LIKE) ** 2))
        return np.mean(list(explained(sights, seen, looks[total.argmax(1)][zone]).values()))

    def best(self, kind, style, say=lambda *_: None):
        """The finished thing that explains the pictures best, fitted to them, or None if none does well enough."""
        tried, front = [], lambda w: w.views["front"]
        for f in finished(kind, style):     # the front view knows best which way round
            ready = Ready(f)
            w, other = sorted((Worn(self, ready, kind, m) for m in (False, True)), key=front, reverse=True)
            w.gain = self.gain(w, self.coarse[kind])
            tried.append((w, other if front(w) - front(other) < CLOSE else None))
        tried.sort(key=lambda w: -w[0].gain)
        for w, _ in tried:
            say(f"   {w.name:40s} {w.gain:+.3f}")
        if not tried or tried[0][0].gain < TRY[kind]:
            return None
        w = max((w.fitted() for w in tried[0] if w), key=front)
        w.gain = self.gain(w, self.sights[kind])
        say(f"   {w.name + ' fitted':40s} {w.gain:+.3f}")
        return w if w.gain > GAIN[kind] and min(w.overlap().values()) > COVER else None


def skinlike(tones, shades):
    """How unlike skin colours are. In the shade skin is often painted as bright as in the light, only redder."""
    far, own = unlike(tones, shades), np.median(shades, 0)
    red = lambda c: (c[..., 0] - np.minimum(c[..., 1], c[..., 2])) / np.maximum(c[..., 0], 1)         # how strong the colour is
    turn = lambda c: (c[..., 1] - c[..., 2]) / np.maximum(c[..., 0] - np.minimum(c[..., 1], c[..., 2]), 1)      # 0: red, 1: yellow
    flush = (tones[:, 0] > .83 * own[0]) & (red(tones) > red(own)) & (turn(tones) > -.1) & (turn(tones) < turn(own) + .05)
    return np.where(flush, np.minimum(far, .9 * SKINNY), far)


def middle(c):
    """The one colour of a stuff that is seen in light and shade."""
    y = c.sum(1)
    y = np.abs(y - np.percentile(y, LIGHT))
    return np.median(c[y <= max(np.partition(y, len(y) // 5)[len(y) // 5], 1)], 0)


def explained(sights, seen, looks):
    """How much of every picture a model explains, 0 to 1. seen: which triangle every place shows; looks: what each
    looks like in numbers."""
    out = {}
    for s, (_, who) in zip(sights, seen):
        have = np.where(who[..., None] >= 0, looks[who], 0.)
        use = s.use & ((s.want[..., 3] > .5) | (have[..., 3] > .5))
        far = np.linalg.norm(soft(have, 1.)[use] - soft(s.want, 1.)[use], axis=1)
        out[s.name] = (1 / (1 + (far / LIKE) ** 2)).mean()
    return out


def rgb(text):
    return [int(text[i:i + 2], 16) for i in (1, 3, 5)]


def finished(kind, style):
    """The files of ready/ that have a hair or an outfit made for a style, or for the one it is a variety of."""
    for f in sorted(FOLDER.glob("*.json")):
        d = json.loads(f.read_text("utf8"))
        if style.startswith(d["style"]) and any((o.get("bone") == "Head") == (kind == "hair") for o in d["things"]):
            yield f


if __name__ == "__main__":
    import character
    if "--keep" in sys.argv:
        name, model = sys.argv[sys.argv.index("--keep") + 1:][:2]
        keep(f"{name}_{model}", character.HOME / "out" / name / f"{name}_{model}.lowpoly.json", character.load(name), FOLDER)
