"""The faceted body style: a hand-laid cage (cage.py) fitted to a character's picture.

    python facet.py --character <id>        (instead of skull, head, body and assemble)

The cage was read from the style's own picture. For another picture its corners move
by the marks (heights, joints) and by how wide and deep the outline is at each height.
The arms may hang down in the picture (A-pose) or be level: the model's are level.
Of one that is drawn dressed ("dressed" in character.json) the outline is worked out
(dressed.py) and the face is drawn as shapes (face_trace.py): out/<id>/face.txt, which
may be edited in characters/<id>/body/face.txt (see face_paint.py). A character may also
have corners of its own, read from its picture by hand: body/cage.txt (see cage.py).
A style uses this builder when its file has "build": "facet". cage.json holds the marks
and the outline of the picture the cage was read from; --reference writes it again.

Writes out/<id>/<id>.lowpoly.json, face.png and report.json.
"""
import base64
import hashlib
import json
import sys

import numpy as np

import character
import checks
import sheet
import subject
from assemble import cuts, hex_color, png, sample
from cage import Cage, Mesh, own as own_tables, table, whole
from join import crossings
from subject import CHARACTER_DIR, DATA, FLOOR, NAME, OUT, SCALE as S

CAGE = character.HERE / "cage.json"
_file = character.CHARACTERS / NAME / "body.json"
EXTRA = json.loads(_file.read_text("utf8")) if _file.exists() else {}
# Heights the two pictures have in common, from the top
HEIGHTS = ("crown", "brow_inner", "iris", "nose_base", "mouth_middle", "chin", "shoulder", "armpit",
           "waist", "crotch", "knee", "ankle", "sole")
STATIONS = np.arange(36, 180, 4)        # along the arm, where its thickness is measured
SOFT = 5                                # rows over which a measured width is evened out
BENT = 0.03         # a line that misses the profile by less stays straight, in units
WIDER = 0.2          # the lower face of the style is made wider or narrower by no more than this share
STEEP = 3           # a face that falls back this much faster than it goes outwards takes no paint
FLAT = 0.85         # the outer corner of an eye lies no farther behind the tip of the nose than this share of its distance from the middle
RIDGE = 0.11        # half the width of the ridge of a nose, in units (eyes to chin)
APART = 0.3                             # a leg thinner than this share of its outer edge is a gap between the legs that has not opened yet


class Marks:
    """A character's points: rows as in the front view, x from the middle, columns of
    the side view counted forwards from its zero line, in pixels of the front view."""
    def __init__(self, data):
        self.data, self.p = data, data["points"]
        a, b = character.span(data, "front"), character.span(data, "side")
        self.k = (a[1] - a[0]) / (b[1] - b[0])          # side view -> front view
        self.crown, self.side_crown = a[0], b[0]
        v = data["views"]
        self.zero, self.side_zero, self.facing = v["front"]["zero"], v["side"]["zero"], v["side"].get("facing", 1)

    def row(self, key):
        p = self.p[key]
        return p["middle"][1] if "middle" in p else (p["left"][1] + p["right"][1]) / 2

    def at(self, key):
        """(x from the middle, row), mean of both sides."""
        p = self.p[key]
        return np.array([0.0 if "middle" in p else (p["right"][0] - p["left"][0]) / 2, self.row(key)])

    def ahead(self, key):
        return (self.p[key]["side"][0] - self.side_zero) * self.facing * self.k


class Outline:
    """What the pictures show: widths by row, depth by row, the arm's edges."""
    def __init__(self, m, pictures):
        self.m = m
        masks = {}
        for view, a in pictures.items():
            a = a.astype(int)
            far = np.abs(a - np.median(a[:4].reshape(-1, 3), 0)).max(2)
            x, y = m.p["crown"]["middle" if view == "front" else "side"]
            skin = np.median(far[int(y) + 10:int(y) + 40, int(x) - 8:int(x) + 8])
            masks[view] = far > min(skin / 2, 45)
            left, _, right, _ = m.data["views"][view]["measure"]["box"]
            masks[view][:, :max(int(left) - 4, 0)] = masks[view][:, int(right) + 5:] = False
        self.front, self.side = masks["front"], masks["side"]
        self.rows = np.arange(np.ceil(m.crown) + 1, np.floor(m.row("sole")) - 1)

    def half_width(self):
        """Per row: the outer and the inner edge (0 above the crotch), mean of both sides."""
        out = []
        crotch, zero = self.m.row("crotch"), self.m.zero
        for y in self.rows:
            on = np.nonzero(self.front[int(y)])[0] + 0.5 - zero
            edges = []
            for sign in (-1, 1):
                x = np.sort(on * sign)
                x = x[x > 0]
                if not len(x):
                    continue
                # The first unbroken stretch from the middle outwards
                stop = np.nonzero(np.diff(x) > 2.5)[0]
                x = x[:stop[0] + 1] if len(stop) else x
                edges.append((x[-1] + 0.5, x[0] - 0.5 if y > crotch + 2 else 0.0))
            out.append(np.mean(edges, 0) if edges else (np.nan, np.nan))
        return self.filled(out)

    def depth(self):
        """Per row (of the front view): the back and the front of the side view."""
        out, m = [], self.m
        for y in self.rows:
            x = np.nonzero(self.side[int(np.clip(m.side_crown + (y - m.crown) / m.k, 0, len(self.side) - 1))])[0]
            e = (np.array([x[0], x[-1] + 1]) - m.side_zero) * m.facing * m.k if len(x) else np.array([np.nan] * 2)
            out.append(np.sort(e))
        return self.filled(out)

    def filled(self, v):
        v = np.array(v, float)
        for i in range(v.shape[1]):
            ok = ~np.isnan(v[:, i])
            v[:, i] = np.interp(self.rows, self.rows[ok], v[ok, i])
        return v

    def arm(self):
        """The arm in the front view: its lengths and its edges beside the axis, mean of both arms."""
        m = self.m
        joint, elbow, wrist, tip = (m.at(k) for k in ("shoulder", "elbow", "wrist", "fingertip"))
        lengths = np.cumsum([np.linalg.norm(b - a) for a, b in ((joint, elbow), (elbow, wrist), (wrist, tip))])
        return joint, elbow, wrist, lengths

    def thickness(self, stations):
        """Above and below the arm's axis at distances from the joint."""
        joint, elbow, wrist, _ = self.arm()
        out = []
        for d in stations:
            a, b, t = (joint, elbow, d) if d < np.linalg.norm(elbow - joint) else (
                elbow, wrist, d - np.linalg.norm(elbow - joint))
            way = (b - a) / np.linalg.norm(b - a)
            up = np.array([way[1], -way[0]])            # outwards, which is up once the arm is level
            found = []
            for sign in (-1, 1):
                edge = []
                for turn in (up, -up):
                    u = np.arange(0, 80, 0.5)
                    q = a + way * t + turn * u[:, None]
                    on = self.front[np.clip(q[:, 1], 0, self.front.shape[0] - 1).astype(int),
                                    np.clip(self.m.zero + sign * q[:, 0], 0, self.front.shape[1] - 1).astype(int)]
                    edge.append(u[np.argmin(on)] if not on.all() else np.nan)
                found.append(edge)
            out.append(np.mean(found, 0))
        return np.array(out)


def even(v, r=SOFT):
    k = np.hanning(2 * r + 3)[1:-1]
    return np.convolve(np.pad(v, r, "edge"), k / k.sum(), "valid")


def gentle(rows, v):
    """The gentlest curve (second degree) through most of the values. Where the ears,
    the nose or the chin start a few rows higher in one picture, the values jump: those
    rows do not count. Returns a function of the row."""
    lo, hi = rows[0], rows[-1]
    terms = lambda y: np.stack([np.ones_like(u := (np.asarray(y, float) - lo) / (hi - lo) * 2 - 1), u, u * u], -1)
    t, w = terms(rows), np.ones(len(rows))
    for _ in range(25):
        c = np.linalg.lstsq(t * w[:, None], v * w, rcond=None)[0]
        off = np.abs(v - t @ c)
        w = 1 / (1 + (off / max(1.5 * np.median(off), 1e-6)) ** 2)
    return lambda y: terms(np.clip(y, lo, hi)) @ c


def reference(outline):
    """The cage's own picture as numbers."""
    joint, _, _, lengths = outline.arm()
    size = np.linalg.norm(outline.m.at("elbow") - joint), lengths[1]
    ok = STATIONS[STATIONS < size[1]]
    r = lambda a: np.round(a, 2).tolist()
    return {"rows": r(outline.rows), "width": r(outline.half_width()), "depth": r(outline.depth()),
            "stations": r(ok), "arm": r(outline.thickness(ok))}


def traced(cage, m):
    """The same numbers from a cage that was laid under clothes: no picture shows its outline."""
    from body import outline_of
    names = {n: i for i, n in enumerate(cage.points)}
    p = np.array([(x, y, (c - m.side_zero) * m.facing * m.k) for x, y, c in cage.points.values()])
    kept = [(f, part) for f, part in zip(cage.faces, cage.parts) if part not in ("arm", "hand") and not cage.ear & set(f)]
    tris = np.array([[names[f[0]], names[f[i]], names[f[i + 1]]] for f, _ in kept for i in range(1, len(f) - 1)])
    legs = np.repeat([part in ("leg", "foot") for _, part in kept], [len(f) - 2 for f, _ in kept])
    rows = np.arange(np.ceil(m.crown) + 1, np.floor(m.row("sole")) - 1)
    across, inner = outline_of(p, tris, 0, 1, rows)[:, 1], outline_of(p, tris[legs], 0, 1, rows)[:, 0]
    ok = ~np.isnan(inner) & (rows > m.row("crotch") + 2)
    stations, arm = cage.edges()
    return {"rows": rows, "width": np.stack([across, np.interp(rows, rows[ok], inner[ok])], 1),
            "depth": outline_of(p, tris, 2, 1, rows), "stations": stations, "arm": arm}


def body_of(key):
    """A style's own body: its marks and outline, its cage and the cage's [paint]."""
    read = lambda key: json.loads(next(f for f in (character.STYLES / f"{key}.json", character.HERE / "styles" / f"{key}.json")
                                       if f.exists()).read_text("utf8"))
    style = read(key)
    if "body" in style:             # it was saved from a character that has another style's body
        key, style = style["body"], read(style["body"])
    mesh = character.HERE / f"mesh_{key}.json"
    if mesh.exists():
        own = json.loads(mesh.read_text("utf8"))
        m = Marks(own)
        cage = Mesh(own.pop("mesh"), m.at("shoulder"), np.ptp([m.at(k)[0] for k in ("shoulder", "wrist")]))
        return {**own, "reference": traced(cage, m)}, cage, []
    if "cage" not in style:
        return json.loads(CAGE.read_text("utf8")), Cage(), []
    tables, paint = own_tables((character.HERE / style["cage"]).read_text("utf8"))
    cage, own = Cage(tables), {"views": style["views"], "points": style["points"]}
    return {**own, "reference": traced(cage, Marks(own))}, cage, paint


def is_human(key):
    """Whether a style has the proportions of real people: then the face is the picture's own (face_photo.py)."""
    file = next(f for f in (character.STYLES / f"{key}.json", character.HERE / "styles" / f"{key}.json") if f.exists())
    style = json.loads(file.read_text("utf8"))
    return is_human(style["body"]) if "body" in style else style.get("human", False)


def bases():
    """The marks and the cage of every faceted style that comes with the program."""
    for file in sorted((character.HERE / "styles").glob("*.json")):
        if json.loads(file.read_text("utf8")).get("build") == "facet":
            own, cage, _ = body_of(file.stem)
            yield Marks(own), cage


def long_eared(m):
    """Far out from the head, with the end as high as the top (a round one that sticks out ends lower)."""
    top, low = m.row("ear_top"), m.row("ear_bottom")
    return m.row("ear_outer") < top + .2 * (low - top) and m.at("ear_outer")[0] - m.at("ear_top")[0] > .35 * (m.row("chin") - m.row("iris"))


class Fit:
    """Moves the cage from its own picture onto the character's."""
    def __init__(self, own, data, outline, cage):
        self.a, self.b, self.cage = Marks(own), Marks(data), cage
        ref = own["reference"]
        a, b = self.a, self.b
        self.from_rows = np.array([a.row(k) for k in HEIGHTS])
        self.to_rows = np.array([b.row(k) for k in HEIGHTS])
        self.rows = np.array(ref["rows"])
        moved = self.row(self.rows)
        width, depth = np.array(ref["width"]), np.array(ref["depth"])
        there = lambda v: np.stack([np.interp(moved, outline.rows, v[:, i]) for i in (0, 1)], 1)
        new_width, new_depth = there(outline.half_width()), there(outline.depth())
        self.size = (b.row("sole") - b.crown) / (a.row("sole") - a.crown)
        grow = lambda v, w: np.clip(v / np.maximum(w, 1), 0.5 * self.size, 2 * self.size)
        k = grow(new_width[:, 0], width[:, 0])
        chin, neck, armpit = a.row("chin"), a.row("neck"), a.row("armpit")
        # The head as a whole, by gentle curves
        face = (self.rows > a.crown + 6) & (self.rows < chin - 2)
        self.wide = gentle(self.rows[face], k[face])
        self.moves = [gentle(self.rows[face], new_depth[face, i] - self.size_of(chin) * depth[face, i]) for i in (0, 1)]
        self.ends = depth[face, 0].min(), depth[face, 1].max()
        # From the neck to under the armpits the arms are in the way: carried over between the marks
        below = self.rows > armpit + 0.02 * (a.row("sole") - a.crown)
        throat = (self.rows > chin + 1) & (self.rows <= neck + 3)
        across = lambda n: b.at(n)[0] / a.at(n)[0]
        knots = [(chin, self.wide(chin)), (neck, np.median(k[throat])), (a.row("shoulder"), across("shoulder")), (armpit, across("armpit"))]
        k[~below] = np.interp(self.rows[~below], *zip(*knots, (self.rows[below][0], k[below][0])))
        self.outer = even(k)
        self.edges = [even(v) for v in (width[:, 0], width[:, 1], new_width[:, 0], new_width[:, 1])]
        self.deep = [even(v) for v in (*depth.T, *new_depth.T)]
        self.slight = getattr(outline, "slight", False)
        self.feet = a.row("ankle") if getattr(outline, "human", False) else None     # real feet are moved as a whole:
        if self.feet:           # what they reach from the inside to the outside and from the heel to the toes
            on = self.rows > self.feet + .3 * (self.from_rows[-1] - self.feet)
            low, high = (lambda v: float(np.nanmin(v[on]))), (lambda v: float(np.nanmax(v[on])))
            self.foot = [(low(e[1]), high(e[0]), low(d[0]), high(d[1])) for e, d in ((self.edges[:2], self.deep[:2]), (self.edges[2:], self.deep[2:]))]
            if hasattr(outline, "foot") and (shown := outline.foot()):
                self.foot[1] = shown
        self.neck = 6 if self.slight else 2       # how soon below the chin the trunk's depth counts, not the head's
        # The arms
        joint, elbow, _, self.to_lengths = outline.arm()
        old = [a.at(n) for n in ("shoulder", "elbow", "wrist", "fingertip")]
        self.from_lengths = np.cumsum([np.linalg.norm(q - p) for p, q in zip(old, old[1:])])
        self.joint = joint
        stations = np.array(ref["stations"])
        now = outline.thickness(self.along(stations))
        k = np.clip(now / np.maximum(np.array(ref["arm"]), 1), 0.5 * self.size, 2 * self.size)
        for i in (0, 1):
            ok = ~np.isnan(k[:, i])
            k[:, i] = even(np.interp(stations, stations[ok], k[ok, i]), 3)
        self.stations, self.thick = stations, k
        # At the joint the arm is as thick and as deep, and lies as far forward, as its hole in the chest
        hole = table(cage.t["armhole"])
        there = {n: self.body(*q) for n, q in hole.items()}
        share = lambda p, q, i: abs((there[p] - there[q])[i] / (hole[p] - hole[q])[i])
        away = lambda n: abs((there[n][1] - joint[1]) / (hole[n][1] - a.row("shoulder")))
        self.root = (away("a3"), away("a7")), share("a1", "a5", 2), (there["a1"][2] + there["a5"][2]) / 2
        # ... and starts as far out, which differs from the top of the hole to its bottom
        heights = [a.row("shoulder") - q[1] for q in hole.values()]
        starts = [there[n][0] - joint[0] - self.along(q[0] - a.at("shoulder")[0]) for n, q in hole.items()]
        self.start = np.polyfit(heights, starts, 2)
        self.starts = cage.armpit, cage.top
        self.root_middle = (hole["a1"][2] + hole["a5"][2]) / 2
        self.hand = (self.to_lengths[2] - self.to_lengths[1]) / (self.from_lengths[2] - self.from_lengths[1])

    def row(self, y):
        """Heights between the marks; past the ends at the figure's scale."""
        return np.interp(y, self.from_rows, self.to_rows) + np.minimum(y - self.from_rows[0], 0) + np.maximum(y - self.from_rows[-1], 0)

    def size_of(self, chin):
        """How much larger the head is drawn."""
        return (self.b.row("chin") - self.b.crown) / (chin - self.a.crown)

    def along(self, d):
        return np.interp(d, [0, *self.from_lengths], [0, *self.to_lengths]) + np.maximum(d - self.from_lengths[-1], 0) + np.minimum(d, 0)

    def head(self, x, y, c):
        """A corner of the head, or of what is worn on it -> x, row, forwards, in the character's picture."""
        c, chin = c - self.a.side_zero, self.a.row("chin")
        t = (c - self.ends[0]) / (self.ends[1] - self.ends[0])
        return np.array([x * self.wide(y), float(self.row(y)),
                         self.size_of(chin) * c + (1 - t) * self.moves[0](y) + t * self.moves[1](y)])

    def body(self, x, y, c):
        """A corner of the cage -> x, row, forwards, in the character's picture."""
        at = lambda v: np.interp(y, self.rows, v)
        if self.feet and y > self.feet:
            t, now = np.clip((y - self.feet) / (.3 * (self.from_rows[-1] - self.feet)), 0, 1), y
            leg = self.legs(x, y, c) if t < 1 else 0
            (x0, x1, z0, z1), (u0, u1, w0, w1) = self.foot
            foot = np.array([u0 + (x - x0) / (x1 - x0) * (u1 - u0), float(self.row(now)), w0 + (c - self.a.side_zero - z0) / (z1 - z0) * (w1 - w0)])
            return (1 - t) * leg + t * foot
        return self.legs(x, y, c)

    def legs(self, x, y, c):
        """As body(), by the outline of each row alone."""
        at = lambda v: np.interp(y, self.rows, v)
        whole, chin = self.head(x, y, c), self.a.row("chin")
        if y <= chin:
            return whole
        head, c = whole[2], c - self.a.side_zero
        back, ahead, new_back, new_ahead = map(at, self.deep)
        c = new_back + (c - back) / (ahead - back) * (new_ahead - new_back)
        t = np.clip((y - chin) / (self.a.row("shoulder") - chin) * self.neck, 0, 1)
        c = (1 - t) * head + t * c
        if y > self.a.row("crotch") + 2:
            out, inside, new_out, new_in = map(at, self.edges)
            # Right below the crotch no ground shows between the legs yet: no inner edge to go by
            t = np.clip((y - self.a.row("crotch")) / 12, 0, 1) * np.clip((out - inside) / (APART * out), 0, 1)
            x = (1 - t) * x * at(self.outer) + t * (new_in + (x - inside) / (out - inside) * (new_out - new_in))
        else:
            x = x * at(self.outer)
        return np.array([x, float(self.row(y)), c])

    def throat(self, half, cage):
        """Under a large head on a slight body: the ring where the neck meets the head goes with the neck, along the
        underside of the head."""
        parts = {}
        for f, part in zip(cage.faces, cage.parts):
            for n in f:
                parts.setdefault(n, set()).add(part)
        ring = [n for n, p in parts.items() if n in cage.points and {"head", "torso"} <= p]
        if not self.slight or len(ring) < 3:
            return
        old = np.array([half[n] for n in ring])
        slope = np.polyfit(old[:, 2], old[:, 1], 1)
        neck = self.a.row("neck")
        back, ahead, new_back, new_ahead = (np.interp(neck, self.rows, v) for v in self.deep)
        for n in ring:
            x, _, c = cage.points[n]
            z = new_back + (c - self.a.side_zero - back) / (ahead - back) * (new_ahead - new_back)
            half[n] = np.array([x * np.interp(neck, self.rows, self.outer), np.polyval(slope, z), z])

    def face(self, half, cage, profile):
        """The middle of the face goes along the profile that the side view shows; what lies beside it follows, less
        and less towards the cheeks. (A head that is larger than the style's has no larger nose.)"""
        if profile is None:
            return
        rows, ahead = profile
        of = lambda part: {n for f, q in zip(cage.faces, cage.parts) if q == part for n in f}
        a, head, u = self.a, of("head") - of("torso"), self.b.row("chin") - self.b.row("iris")
        low = a.row("chin") + (.2 * (a.row("chin") - a.row("iris")) if cage.regions else 1)
        front = lambda n: n in cage.points and n in half and cage.points[n][1] < low and cage.points[n][2] > a.side_zero
        inside = lambda n: front(n) and half[n][1] > self.b.crown + .1 * u
        brow = self.brow(half, cage, {n for n in head if front(n)}, profile)
        head |= set(brow)
        middle = sorted((n for n in head if inside(n) and cage.points[n][0] == 0), key=lambda n: half[n][1])
        if len(middle) < 3:
            return
        tip = max((n for n in middle if half[n][1] > self.b.row("iris")), key=lambda n: cage.points[n][2])
        if cage.regions:                # the row of corners nearest to the deepest one of the root of the nose lies in it
            line = [half[n][1] for n in middle if n != tip and n not in cage.button]
            root = (rows > self.b.row("iris") - .15 * u) & (rows < half[tip][1])
            deep = rows[root][ahead[root] < ahead[root].min() + .01 * u].max()            # where the nose begins
            i = int(np.abs(np.array(line) - deep).argmin())
            up, y0, down = line[i - 1], line[i], line[i + 1]
            shift = np.clip(deep - y0, .5 * (up - y0), .5 * (down - y0))
            for n in head:
                if inside(n):
                    x, y, z = half[n]
                    half[n] = np.array([x, y + shift * np.interp(y, (up, y0, down), (0, 1, 0)) * np.clip(1.5 - x / (.16 * u), 0, 1), z])
        # Above its foremost row the forehead keeps the style's shape and goes along, less and less towards the crown
        lift = ahead[0] - np.interp(rows[0], [half[n][1] for n in middle], [half[n][2] for n in middle])
        fade = lambda y: np.clip((y - self.b.crown) / (rows[0] - self.b.crown), 0, 1)
        change = {n: lift * fade(half[n][1]) if half[n][1] < rows[0] else np.interp(half[n][1], rows, ahead) - half[n][2] for n in middle}
        if cage.regions:                # below the profile the chin's round goes as far as what is above it, less and less towards the throat
            throat = max(half[n][2] for n in of("head") & of("torso") if n in half)
            under = lambda n: half[n][1] > rows[-1] or np.interp(half[n][1], rows, ahead) - half[n][2] > .3 * u
            end = max((n for n in middle if not under(n)), key=lambda n: half[n][1])
            back = lambda n: np.clip((half[n][2] - throat) / max(half[end][2] - throat, 1), 0, 1)
            change = {n: change[end] * back(n) if under(n) else v for n, v in change.items()}
        change[tip] = ahead[np.abs(rows - half[tip][1]) < 4].max(initial=half[tip][2] + change[tip]) - half[tip][2]
        middle = [n for n in middle if n not in cage.button]           # it is set on the face at the end, whole
        shell = [n for n in middle if n != tip]
        if cage.regions:
            middle = [n for n in middle if not under(n)]
            eyes = self.b.row("iris")               # what lies between eyes and mouth is the nose alone: the eyes stay where they are
            shell = [n for n in middle if not .02 * u < half[n][1] - eyes < .5 * u]
        by = lambda y, line: np.interp(y, [half[n][1] for n in line], [change[n] for n in line])
        wide, moved = 1.1 * self.b.at("eye_outer")[0], {}
        for n in head:
            if inside(n):
                x, y, z = half[n]
                if cage.regions and under(n):
                    moved[n] = np.array([x, y, z + change[end] * back(n) * np.clip(1 - x / wide, 0, 1)])
                    continue
                ridge = np.clip(1.5 - x / (.16 * u), 0, 1) if cage.regions else np.clip(2 - x / (RIDGE * u), 0, 1)         # the nose's own ridge goes with its tip
                moved[n] = np.array([x, y, z + (change[n] if n in change else
                                                (ridge * by(y, middle) + (1 - ridge) * by(y, shell)) * np.clip(1 - (x / wide) ** 2, 0, 1))])
        half.update(moved)
        if cage.regions:                # nothing beside the root of the nose stands ahead of it
            line = list(zip(*sorted((half[n][1], half[n][2]) for n in middle)))
            for n in moved:
                x, y, z = half[n]
                if x < .3 * u and -.3 * u < y - eyes and y < half[tip][1]:
                    half[n] = np.array([x, y, min(z, np.interp(y, *line) - .1 * x)])
            if cage.button:
                self.button(half, cage, {n for n in head if n not in cage.ear}, profile)
        else:                           # a smooth one has corners enough
            if len(brow) > 2:           # the front of the forehead is one plain
                a, n, b = (half[n] for n in brow[:3])
                n[2] = a[2] + (n[0] - a[0]) / (b[0] - a[0]) * (b[2] - a[2])
            self.bent(half, cage, middle, tip, profile)
            cage.creased({"BRIDGE", "BRIDGEs", "LIP"} | {n for n in cage.points if n.startswith("BROW")})

    def button(self, half, cage, head, profile):
        """A round nose stays a ball: it goes, whole, to where the side view shows it, as high as it is there and about
        as large as such noses are."""
        from smooth_face import BUTTON, ball, plate
        (rows, ahead), eyes, u = profile, self.b.row("iris"), self.b.row("chin") - self.b.row("iris")
        skins = [n for n in head if n in half and n not in cage.button and half[n][2] > 0]
        at = np.array([half[n] for n in skins if half[n][0] < .6 * u and abs(half[n][1] - eyes - .3 * u) < .5 * u]) / u
        skin = lambda q: plate(at[:, :2], at[:, 2], np.atleast_2d(np.asarray(q, float) / u)) * u
        on = (rows > eyes + .1 * u) & (rows < self.b.row("nose_base") + .12 * u)
        if not on.any():
            return
        rows, beyond = rows[on], ahead[on] - skin(np.stack([0 * rows[on], rows[on]], 1))
        high = max(beyond.max(), .03 * u)
        seen = rows[beyond >= min(.35 * high, beyond.max())]
        tall = np.clip(np.ptp(seen) / 2 / .8, .85 * BUTTON[1] * u, 1.15 * BUTTON[1] * u)
        middle, row = [half[n][1] for n in skins if half[n][0] == 0], (seen.min() + seen.max()) / 2
        over, under = max(y for y in middle if y < row), min(y for y in middle if y > row)
        tall = min(tall, (under - over) / 2 - .02 * u)
        row = np.clip(row, over + tall + .02 * u, under - tall - .02 * u)
        for n, q in zip(cage.button, ball(row, (tall * BUTTON[0] / BUTTON[1], tall), high, skin)):
            half[n] = q

    def brow(self, half, cage, front, profile):
        """The forehead stands ahead of the root of the nose. A style whose forehead goes down to the eyes in one piece
        gets one more row of corners at the brows, where the profile is farthest from that straight line. Returns those, from the middle outwards."""
        (rows, ahead), eyes, u = profile, self.b.row("iris"), self.b.row("chin") - self.b.row("iris")
        middle = sorted((n for n in front if cage.points[n][0] == 0), key=lambda n: half[n][1])
        i = next(i for i, n in enumerate(middle) if half[n][1] > eyes - .15 * u)
        top, root = middle[i - 1], middle[i]
        if cage.regions or i == 0 or half[top][1] > eyes - .55 * u:         # a smooth one has rows enough
            return []
        y = np.linspace(eyes - .5 * u, eyes - .2 * u, 13)
        y = y[int((np.interp(y, rows, ahead) - (ahead[0] + (y - rows[0]) / (half[root][1] - rows[0]) * (np.interp(half[root][1], rows, ahead) - ahead[0]))).argmax())]
        lines = {tuple(sorted(e, key=lambda n: half[n][1])) for f, q in zip(cage.faces, cage.parts) if q == "head" and not cage.ear & set(f)
                 for e in zip(f, [*f[1:], f[0]]) if set(e) <= front}
        wide = self.b.at("eye_outer")[0]
        new = []
        for a, b in sorted(lines, key=lambda e: -sum(half[n][0] for n in e)):         # from the outside: the hollow then ends beside the nose, and the eyes stay level
            if half[a][1] < y < half[b][1]:
                t = (y - half[a][1]) / (half[b][1] - half[a][1])
                if (1 - t) * half[a][0] + t * half[b][0] < wide:
                    name = f"BROW{len(new)}"
                    cage.split(a, b, name, (1 - t) * cage.points[a] + t * cage.points[b])
                    half[name] = (1 - t) * half[a] + t * half[b]
                    new.append(name)
        return new[::-1]

    def bent(self, half, cage, middle, tip, profile):
        """The bridge of the nose and the chin are no straight lines: one more corner where the profile is farthest from them."""
        (rows, ahead), u = profile, self.b.row("chin") - self.b.row("iris")
        i = middle.index(tip)
        for name, a, b in (("BRIDGE", middle[i - 1], tip), ("LIP", *middle[-2:])):
            y0, y1 = half[a][1], half[b][1]
            y = np.linspace(y0 + .25 * (y1 - y0), y1 - .25 * (y1 - y0), 15)
            off = np.interp(y, rows, ahead) - np.interp(y, (y0, y1), (half[a][2], half[b][2]))
            k = int(np.abs(off).argmax())
            if name == "LIP" and (i > len(middle) - 4 or abs(off[k]) < BENT * u):       # every corner more is an edge more in the light:
                continue                                                                # not where the style's face is one smooth shell
            t = (y[k] - y0) / (y1 - y0)
            sides = [(a, b)]
            near = lambda n: [m for m in half if m in cage.points and m not in middle and abs(half[m][1] - half[n][1]) < 1.5 and 0 < half[m][0] < RIDGE * u
                              and any(m in f and n in f for f in cage.faces)]
            if name == "BRIDGE" and near(a) and near(b):        # a ridge with an edge on either side
                sides.append((near(a)[0], near(b)[0]))
            for (p, q), new in zip(sides, (name, name + "s")):
                cage.split(p, q, new, (1 - t) * cage.points[p] + t * cage.points[q])
                half[new] = (1 - t) * half[p] + t * half[q] + (0, 0, off[k])
        # The nose stands on the cheek: a wing ahead of it or behind it would catch the light as a line
        base = middle[i + 1]
        for n, c in [(n, c) for f in cage.faces if len(f) == 3 and base in f and tip not in f for n in f for c in f
                     if len({n, c, base}) == 3 and 0 < half[n][0] < min(half[c][0], .2 * u)]:
            beyond = next((q for f in cage.faces if base in f and c in f and n not in f for q in f if q not in (base, c)), None)
            if beyond:
                o, p, q = (np.array(half[k]) for k in (base, c, beyond))
                s = np.linalg.solve(np.stack([(p - o)[:2], (q - o)[:2]], 1), (half[n] - o)[:2])
                half[n] = np.array([*half[n][:2], o[2] + s @ [(p - o)[2], (q - o)[2]]])

    def cheeks(self, half, cage, seen):
        """The lower face as wide as the picture shows it: hair may hide some of it, but it is no narrower than what shows."""
        from body import outline_of
        rows, edge, free = seen
        faces = [f for f, q in zip(cage.faces, cage.parts) if q == "head" and not cage.ear & set(f)]
        names = sorted({n for f in faces for n in f})
        p, at = np.array([half[n] for n in names]), {n: i for i, n in enumerate(names)}
        tris = np.array([(at[f[0]], at[f[i]], at[f[i + 1]]) for f in faces for i in range(1, len(f) - 1)])
        if len(rows) < 5:
            return
        k = edge / outline_of(p, tris, 0, 1, rows)[:, 1]
        most = min(WIDER, sheet.HUMAN if self.human else 1)
        k = np.clip(np.where(free, k, np.maximum(k, 1)), 1 - most, 1 + most)
        u, ear = self.b.row("chin") - self.b.row("iris"), np.array([half[n] for n in cage.ear])
        near = np.abs(rows[:, None] - rows) < .06 * u
        k = np.array([np.median(k[q]) for q in near])
        if self.human:
            k = np.convolve(np.pad(k, 6, "edge"), np.ones(13) / 13, "valid")
        eyes, chin = self.b.row("iris"), self.b.row("chin")
        whole = outline_of(p, tris, 0, 1, p[:, 1])[:, 1]
        for (x, y, z), n, w in zip(p, names, whole):
            if eyes < y < chin and x > 0 and w > 0 and n not in cage.roots:
                more = np.interp(y, [eyes, *rows, chin], [1, *k, 1]) - 1
                away = np.linalg.norm(ear - (x, y, z), axis=1).min() / (.3 * u) if cage.regions else 1         # what an ear stands on stays under it
                away = max(away - .6, 0) if self.human else away
                half[n] = np.array([x * (1 + more * min(x / w, 1) * min(away, 1)), y, z])

    def front(self, half, cage):
        """The flat front of the face is as wide as the eyes: past its edge they would go on round the side."""
        u, (eye, row) = self.b.row("chin") - self.b.row("iris"), self.b.at("eye_outer")
        ahead = lambda n: n in half and n in cage.points and half[n][2] > .3 * u
        head = [f for f, q in zip(cage.faces, cage.parts) if q == "head"]
        lines = {frozenset((a, b)) for f in head for a, b in zip(f, [*f[1:], f[0]]) if ahead(a) and ahead(b)}
        across = [np.interp(row, *zip(*sorted((half[n][1], half[n][0]) for n in line))) for line in lines
                  if min(half[n][1] for n in line) < row < max(half[n][1] for n in line)]
        if cage.regions:
            self.flat(half, {n for f in head for n in f if n in half and n not in cage.ear}, u, eye, row)
        if cage.regions or not across or max(across) >= eye:            # (a smooth one has no edge there)
            return
        behind = [half[n][0] for f in head for n in f if n in half and not ahead(n) and abs(half[n][1] - row) < .5 * u and n not in cage.ear]
        more = min(eye + .04 * u, .95 * max(behind, default=9e9)) / max(across) - 1
        for n in {n for line in lines for n in line}:
            far = np.clip(1.5 - abs(half[n][1] - row) / (.6 * u), 0, 1)          # all of it beside the eye
            half[n] = half[n] * (1 + max(more, 0) * far * min(half[n][0] / max(across), 1) ** 2, 1, 1)         # not the nose

    def turns(self, half, cage):
        """How far from the middle the front of a smooth head turns away: what is painted beyond would be drawn out into lines, down to the ears."""
        row, cuts = -self.b.row("iris"), []
        for f, part in zip(cage.faces, cage.parts):
            if part != "head" or cage.ear & set(f):
                continue
            p = [half[n] for n in f]
            x = [(a + (b - a) * (row - a[1]) / (b[1] - a[1]))[[0, 2]] for a, b in ((np.array(p[i - 1]), np.array(p[i])) for i in range(len(p))) if (a[1] - row) * (b[1] - row) < 0]
            if len(x) == 2 and min(x[0][1], x[1][1]) > 0:
                cuts.append(sorted(map(tuple, x)))
        steep = [a[0] for a, b in cuts if a[1] - b[1] > STEEP * (b[0] - a[0])]
        return max(min(steep, default=9e9), self.b.at("eye_outer")[0])

    def flat(self, half, head, u, eye, row):
        """The front of a smooth head turns away no sooner than faces are drawn: seen from the side its eyes would be too long."""
        tip = max(half[n][2] for n in head if row < half[n][1] < row + .7 * u)
        beside = sorted((half[n][0], half[n][2]) for n in head if abs(half[n][1] - row) < .2 * u and half[n][2] > 0)
        have = np.interp(eye, *zip(*beside))
        more = tip - FLAT * eye - have
        if more <= 0:
            return
        for n in head:
            x, y, z = half[n]
            t = np.clip((x / eye - .3) / .7, 0, 1)
            part = t * t * (3 - 2 * t) * np.clip(1.6 - abs(y - row) / (.6 * u), 0, 1) * np.clip(1 - (have - z) / (.7 * u), 0, 1)
            half[n] = np.array([x, y, z + more * part])

    def ears(self, half, cage, outline):
        """Draws the ears out to the point that is marked: round ones may become long. (Both have the
        same corners.) Long ones pushed in would be flat: round ears come from a base that has them."""
        u = self.b.row("chin") - self.b.row("iris")
        roots = lambda p: np.mean([p[n] for n in cage.roots], 0)
        a, there = self.a, cage
        if long_eared(a) and not long_eared(self.b):
            a, there = next((m, c) for m, c in bases() if not long_eared(m))
            old = {n: np.array([x, y, (c - a.side_zero) * a.facing * a.k]) for n, (x, y, c) in there.points.items()}
            for n in cage.ear:
                half[n] = roots(half) + (old[n] - roots(old)) * u / (a.row("chin") - a.row("iris"))
        top, tip, low = (a.at(k) for k in ("ear_top", "ear_outer", "ear_bottom"))
        far = max(cage.ear, key=lambda n: there.points[n][0])
        want = np.array([*self.b.at("ear_outer"), self.b.ahead("ear_outer")]) - half[far]
        v, w = tip - top, low - top
        stands_out = a is self.a and not long_eared(a) and not long_eared(self.b) and want[0] > .1 * u
        for n in cage.ear:
            q = there.points[n][:2] - top
            share = (q[0] * w[1] - q[1] * w[0]) / (v[0] * w[1] - v[1] * w[0])      # 1 at the tip, 0 at the head
            share = np.clip(share, 0, 1.1)
            if stands_out:              # all of its rim, or it would end in a point
                share = share ** .35
            half[n] = half[n] + share * want
        rim = outline.ear() if stands_out or long_eared(self.a) and not long_eared(self.b) else None
        if rim is None or cage.regions:
            return
        # A round ear whose edge the picture shows on both sides: every corner as far out as that edge, in its row
        (rows, edge), old = rim, there.points
        line = lambda p, y: np.interp(y, *zip(*sorted((p[n][1], p[n][0]) for n in there.roots)))
        lo, hi = (f(old[n][1] for n in cage.ear) for f in (min, max))
        outer = sorted(((old[n][1], old[n][0]) for n in cage.ear if n[0] == "R"))
        now, tip = {n: half[n] for n in cage.roots}, max(cage.ear, key=lambda n: old[n][0])
        z = lambda p, k: np.mean([p[n][2] for n in k])
        level, before = line(now, half[tip][1]), line(old, old[tip][1])
        size, ends = np.ptp(rows) / (hi - lo), (z(old, cage.roots), old[tip][2], z(now, cage.roots), half[tip][2])
        for n in cage.ear:
            (x, y), deep = old[n][:2], old[n][2]
            row = rows[0] + (y - lo) / (hi - lo) * (rows[-1] - rows[0])
            t = (x - line(old, y)) / max(np.interp(y, *zip(*outer)) - line(old, y), 1)
            out = line(now, row) + t * (np.interp(row, rows, edge) - line(now, row))
            along = lambda x, x0, x1: max((x - x0) / (x1 - x0), 0)          # a flat ear that turns back from the head, a little hollow
            t, was = along(out, level, edge.max()), along(x, before, old[tip][0])
            half[n] = np.array([out, row, ends[2] + t * (ends[3] - ends[2]) + min(size, 1) * (deep - ends[0] - was * (ends[1] - ends[0]))])
        half["HF"] = half["HF"] + (0, 0, .04 * u)           # in front of the lines from the head to the rim
        # The bottom of the hollow, between its edge and the back of the ear
        ring, behind = (np.mean([half[n] for n in k if n in half], 0) for k in (("H1", "H2", "H3", "HF"), ("R1", "R2", "R3", "Bt", "Bb")))
        half["HQ"] = np.array([*ring[:2], .55 * ring[2] + .45 * behind[2]])

    def arm(self, d, up, c):
        """A corner of the level arm -> x, row, forwards."""
        past = max(d - self.from_lengths[1], 0) / 20            # from the wrist on, the hand's own size
        k = np.interp(d, self.stations, self.thick[:, 0 if up > 0 else 1])
        deep = np.interp(d, self.stations, self.thick.mean(1))
        t = min(past, 1)
        palm = self.hand * EXTRA.get("hand_width", 0.5) / 0.5
        k, deep = k + t * (self.hand - k), deep + t * (palm - deep)
        middle = self.a.p["shoulder"]["side"][0]
        own = self.b.ahead("shoulder") + (c - middle) * deep
        t = np.clip(d / 45, 0, 1)
        t = t * t * (3 - 2 * t)
        k = (1 - t) * self.root[0][0 if up > 0 else 1] + t * k
        c = (1 - t) * (self.root[2] + (c - self.root_middle) * self.root[1]) + t * own
        out = self.joint[0] + float(self.along(d)) + (1 - t) * np.polyval(self.start, np.clip(up, *self.starts))
        return np.array([out, self.joint[1] - up * k, c])


class Own:
    """Stands in for Fit where the corners were read from the character's own picture:
    everything stays where it is, only the arms are listed level."""
    def __init__(self, m, cage):
        self.a, self.b, self.cage = m, m, cage
        p = [m.at(n) for n in ("shoulder", "elbow", "wrist", "fingertip")]
        self.joint = p[0]
        self.to_lengths = self.from_lengths = np.cumsum([np.linalg.norm(b - a) for a, b in zip(p, p[1:])])
        self.stations, self.thick, self.root = np.array([0.0]), np.ones((1, 2)), ((1, 1),)

    def row(self, y):
        return y

    def along(self, d):
        return d

    def body(self, x, y, c):
        return np.array([x, y, (c - self.a.side_zero) * self.a.facing * self.a.k])

    head = body

    def arm(self, d, up, c):
        return self.body(self.joint[0] + d, self.joint[1] - up, c)


def relaxed(cage, tables, droop):
    """The style's hand with its fingers bent as far as the picture's (Under.droop), and no longer for it."""
    if droop is None or not isinstance(cage, Cage):
        return cage
    wrist = max(q[0] for n, q in cage.limb.items() if n.startswith("x9_"))
    fingers = lambda c: [q for n, q in c.limb.items() if n[0] == "G"]
    reach = max(q[0] for q in fingers(cage)) - wrist
    best = None
    for bent in np.arange(.1, 1.01, .15):
        curl, lengths = [bent * q for q in cage.t["curl"]], cage.t["fingers"]
        new = Cage({**tables, "curl": curl})
        over = max(q[0] for q in fingers(new)) - wrist - reach
        new = Cage({**tables, "curl": curl, "fingers": [q - over * q / max(lengths) for q in lengths]})
        q = np.array(sorted((q[0], q[1]) for q in fingers(new)))
        low = -q[np.abs(q[:, 0] - wrist - .85 * reach) < .2 * reach, 1].mean() / reach
        if best is None or abs(low - droop) < best[0]:
            best = abs(low - droop), new
    return best[1]


OWN = CHARACTER_DIR / "body" / "cage.txt"
PLAIN = "#8f8a82"           # underwear where the clothes hide the character's own


def fitted(data, pictures):
    """(fit, its cage's [paint], outline): a character's own corners stay where they are,
    those of its style are moved onto its picture."""
    m = Marks(data)
    if OWN.exists():
        tables, paint = own_tables(OWN.read_text("utf8"))
        return Own(m, Cage(tables)), paint, None
    own, cage, paint = body_of(data["style"])
    if data.get("dressed"):         # hair and clothes on: the outline is worked out, not measured
        from dressed import Under
        outline = Under(Marks(own), own["reference"], m, pictures, HEIGHTS, is_human(data["style"]))
        cage = relaxed(cage, getattr(cage, "own", {}), outline.droop())
    else:
        outline = Outline(m, pictures)
    return Fit(own, data, outline, cage), paint, outline


# ------------------------------------------------------------------ colours and face

def patch(a, x, y, r=2):
    x, y = int(x), int(y)
    return np.median(a[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3), 0)


def colours(front, m):
    """The skin, and the shorts below the waist."""
    crown, brow = m.row("crown"), m.row("brow_inner")
    unit = m.row("chin") - crown
    x0, y0 = m.zero - 0.45 * unit, crown
    a = front[int(y0):int(m.row("waist")), int(x0):int(m.zero + 0.45 * unit)].reshape(-1, 3).astype(float)
    there = np.median([patch(front, m.zero + s * 0.1 * unit, brow - h * unit) for s in (-1, 1) for h in (0.14, 0.22, 0.3)], 0)
    share = lambda c: c / c.sum(-1, keepdims=True)
    a = a[np.abs(share(a) - share(there)).sum(1) < 0.09]
    # As bright as the lit parts, as warm as the whole: strong light bleaches a colour
    light = a.sum(1)
    skin = np.minimum(share(np.median(a, 0)) * np.percentile(light, 72), 255)
    y0, y1 = m.row("waist"), m.row("crotch")
    suit = np.median([patch(front, m.zero + s * 0.12 * unit, y0 + t * (y1 - y0)) for s in (-1, 1) for t in (0.5, 0.6, 0.7)], 0)
    return skin, suit


def blobs(on):
    """Numbers the separate spots of a mask from 1."""
    out, n = np.zeros(on.shape, int), 0
    for start in zip(*np.nonzero(on)):
        if out[start]:
            continue
        n += 1
        out[start], todo = n, [start]
        while todo:
            i, j = todo.pop()
            for q in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= q[0] < on.shape[0] and 0 <= q[1] < on.shape[1] and on[q] and not out[q]:
                    out[q] = n
                    todo.append(q)
    return out


def parted(joined, light, y):
    """A brow and an eye that touch: 1 the upper, 2 the lower. A lower and lower limit
    of brightness pulls them apart; from there each grows back over the shadow."""
    for limit in np.percentile(light[joined], np.arange(95, 20, -5)):
        cores = blobs(joined & (light < limit))
        large = [i for i in range(1, cores.max() + 1) if (cores == i).sum() > 0.12 * joined.sum()]
        if len(large) == 2:
            break
    else:
        return np.where(y < np.median(y[joined]), 1, 2)
    up, low = sorted(large, key=lambda i: y[cores == i].mean())
    out = np.where(cores == up, 1, np.where(cores == low, 2, 0))
    while (left := joined & (out == 0)).any():
        before = out
        for q in [np.roll(out, n, axis) for axis in (0, 1) for n in (1, -1)]:
            out = np.where((out == 0) & joined, q, out)
        if (before == out).all():
            return np.where(left, 2, out)
    return out


def face_image(front, m, skin):
    """Brows, eyes and mouth as flat shapes with clean edges: everything in the picture
    that is much darker than the skin beside it, or as good as white. The facets' own
    light and shade stay out. Returns the PNG, its middle (x, row) and size in pixels."""
    unit = m.row("chin") - m.row("crown")
    half = max(m.at("eye_outer")[0], m.at("brow_outer")[0]) + 0.05 * unit
    top = min(m.row("brow_inner"), m.row("brow_outer")) - 0.09 * unit
    bottom = m.row("mouth_middle") + 0.06 * unit
    k = 512 / (2 * half)
    w, h = 512, int(round((bottom - top) * k))
    x, y = np.meshgrid((np.arange(w) + 0.5) / k - half, (np.arange(h) + 0.5) / k + top)
    a = front.astype(float)
    c = sample(a, x + m.zero, y)
    light, tone = c.mean(2), c.max(2) - c.min(2)
    plain = skin.mean()
    # Boxes round the marks; between them there is only skin
    eye = [np.array([m.at(n)[0], m.row(n)]) for n in ("eye_inner", "eye_outer", "eye_top", "eye_bottom")]
    side = np.abs(x)
    pad = 0.035 * unit
    near = lambda x0, x1, y0, y1: (side > x0) & (side < x1) & (y > y0) & (y < y1)
    brows = near(m.at("brow_inner")[0] - pad, m.at("brow_outer")[0] + 1.5 * pad,
                 min(m.row("brow_inner"), m.row("brow_outer")) - 2.2 * pad, eye[2][1] + 0.3 * pad)
    eyes = near(eye[0][0] - 1.5 * pad, eye[1][0] + pad, eye[2][1] - pad, eye[3][1] + pad)
    mouth = near(-1, m.at("mouth_corner")[0] + pad, m.row("mouth_middle") - pad, m.row("mouth_middle") + pad)
    step = lambda v, at, wide: np.clip((v - at) / wide + 0.5, 0, 1)
    sharp = 26                      # brightness over which an edge fades
    dark = step(-light, -0.52 * plain, sharp) * (brows | eyes)
    # White: the skin's colour is gone from it
    dull = step(-tone / np.maximum(light, 1), -0.17, 0.05) * step(light, 0.8 * plain, sharp) * eyes
    # The mouth is a thin line, only a little darker than the skin above and below it
    lift = int(round(0.045 * unit * k))
    around = np.minimum(np.roll(light, lift, 0), np.roll(light, -lift, 0))
    line = step(around - light, 0.12 * plain, 0.1 * plain) * mouth
    alpha = np.maximum(np.maximum(dark, dull), line)
    ink = lambda want: np.median(c[want], 0) if want.any() else np.array([30.0, 22, 18])
    lips = ink(line > 0.9)
    # Each dark spot in one colour: a brow's or an eye's
    lid = eye[2][1] - 0.4 * pad     # a spot that reaches well above this row is a brow
    spots = blobs(dark > 0.85)
    # Shadow beside them is not drawn
    close = spots > 0
    for _ in range(4):
        close = close | np.roll(close, 1, 0) | np.roll(close, -1, 0) | np.roll(close, 1, 1) | np.roll(close, -1, 1)
    dark = dark * close
    alpha = np.maximum(np.maximum(dark, dull), line)
    kind = np.where(y < lid, 1, 2) * (dark <= 0.85) * -1            # soft edges: decided by what they touch
    for i in range(1, spots.max() + 1):
        rows, joined = y[spots == i], spots == i
        if rows.min() < lid - pad and rows.max() > eye[2][1] + 2 * pad:     # brow and eye in one
            kind = np.where(joined, parted(joined, light, y), kind)
        else:
            kind[joined] = 1 if np.mean(rows < lid) > 0.5 else 2
    for _ in range(6):
        for q in [np.roll(kind, n, axis) for axis in (0, 1) for n in (1, -1)]:
            kind = np.where((kind < 0) & (q > 0), q, kind)
    brow = np.abs(kind) == 1
    solid = dark > 0.95
    brow_ink, pupil = ink(solid & brow), ink(solid & eyes & ~brow & (y > eye[2][1] + pad))
    white, d = np.array([238.0, 238, 236]), dark[..., None]
    out = np.where(brow[..., None], brow_ink, pupil * d + white * (1 - d))
    out = np.where(mouth[..., None], lips, out)
    rgba = np.dstack([out, alpha * 255]).round().clip(0, 255).astype(np.uint8)
    rgba[rgba[..., 3] < 3] = 0
    return png(rgba), (0.0, (top + bottom) / 2), (2 * half, bottom - top)


# ------------------------------------------------------------------ all of it

def missed(p, tris, own, outline, hidden=False):
    """Mean distance in pixels between the model's outline and the picture's (or the one worked
    out under the clothes), row by row where the arms are not in the way."""
    from body import outline_of
    m, out = outline.m, {}
    width, depth = outline.half_width(), outline.depth()
    solid = ~np.isin(own, ("arm", "hand"))
    for name, lo, hi in (("head", m.crown + 3, m.row("chin") - 3), ("body", m.row("armpit") + 6, m.row("crotch") - 4),
                         ("legs", m.row("crotch") + 12, m.row("sole") - 6)):
        rows = np.arange(np.ceil(lo), hi)
        use = tris[solid & (p[tris].mean(1)[:, 0] > 0 if name == "legs" else True)]
        got, deep = outline_of(p, use, 0, 1, -rows), outline_of(p, use, 2, 1, -rows)
        want = lambda v, i: np.interp(rows, outline.rows, v[:, i])
        if name == "head" and hidden:
            continue
        if name == "head":          # with the ears, down to their tips
            wide = np.array([np.ptp(np.nonzero(outline.front[int(y)])[0]) + 1 for y in rows]) / 2
        else:
            wide = want(width, 0)
        out[f"front {name}"] = float(np.nanmean(np.abs(got[:, 1] - wide)))
        if name != "body":          # the arm hides it there
            out[f"side {name}"] = float(np.nanmean(np.abs(deep - np.stack([want(depth, 0), want(depth, 1)], 1))))
    return out


def main():
    data = character.load(NAME)
    pictures = {v: np.load(OUT / f"{v}.npy") for v in ("front", "side")}
    if "--reference" in sys.argv:
        CAGE.write_text(json.dumps({"views": data["views"], "points": data["points"],
                                    "reference": reference(Outline(Marks(data), pictures))}), "utf8")
        print(f"{CAGE.name}: marks and outline of {NAME} kept")
        return 0
    laid, hidden = OWN.exists(), data.get("dressed", False)
    human = hidden and not laid and is_human(data["style"])
    fit, paint, outline = fitted(data, pictures)
    m, cage = fit.b, fit.cage
    half = {n: fit.body(*q) for n, q in cage.points.items()}
    if data.get("dressed") and not OWN.exists():
        fit.throat(half, cage)
    if hidden and not laid:
        fit.human = human
        fit.face(half, cage, outline.profile())
        fit.cheeks(half, cage, outline.cheeks())
        fit.front(half, cage)
        fit.ears(half, cage, outline)
    half.update({n: fit.arm(*q) for n, q in cage.limb.items()})
    half = {n: (0.0 if cage.points.get(n, (1,))[0] == 0 else x, -y, z) for n, (x, y, z) in half.items()}
    names, px, faces, parts = whole(half, cage.faces, cage.parts, bool(paint or cage.regions))
    k = data["height"] / (m.row("sole") - m.crown)
    floor = px[:, 1].min()
    p = np.round((px - (0, floor, 0)) * k, 6)

    tris = np.array([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)])
    part_of_tri = np.repeat(np.array(parts), [len(f) - 2 for f in faces])
    top, hits = checks.topology(tris), crossings(p, tris)
    gap = max(np.abs(p - q).sum(1).min() for q in p * (-1, 1, 1))
    ok = (not any(top[n] for n in ("open_edges", "crowded_edges", "inconsistent_edges", "pinched_vertices"))
          and top["parts"] == 1 and top["euler"] == 2 and not hits and gap < 3e-6)
    miss = {} if laid else missed(px, tris, part_of_tri, outline, hidden)      # compare.py shows a dressed one
    print(f"faceted character {'PASS' if ok else 'FAIL'}  {len(tris)} tris  height {np.ptp(p[:, 1]):.3f} m")
    print("  ", top)
    print(f"   triangles through each other {len(hits)}  left/right difference {gap * 1000:.6f} mm")
    for q in hits[:8]:
        print("      at", np.round(q, 3))
    if miss:
        print("   outline, mean distance in pixels: " + "  ".join(f"{n} {v:.2f}" for n, v in miss.items()))
    (OUT / "report.json").write_text(json.dumps({
        "ok": bool(ok), "tris": len(tris), "points": len(p), "height": float(np.ptp(p[:, 1])),
        "crossings": [[round(float(v), 5) for v in q] for q in hits], "inward": 0,
        "closed": not top["open_edges"] and top["parts"] == 1, "mirror_mm": round(float(gap) * 1000, 4),
        "outline_px": {n: round(v, 2) for n, v in miss.items()}, "pixel_mm": round(k * 1000, 3)}), "utf8")

    # Joint lines: assemble.py works in the frame of subject.py, with the arms level
    part_of = np.array(["torso"] * len(p), object)
    for wanted in ("foot", "leg", "hand", "arm", "head", "hips", "torso"):      # the last one keeps a shared point
        part_of[sorted({i for f, part in zip(faces, parts) if part == wanted for i in f})] = wanted
    part_of[part_of == "hips"] = "torso"
    x, y = fit.joint
    level = {"shoulder": (x, y), **{n: (x + d, y) for n, d in zip(("elbow", "wrist", "fingertip"), fit.to_lengths)}}
    low = m.row("sole")

    def mark(key):
        """In the frame, from the pixels of the picture."""
        u, v = level[key] if key in level else m.at(key)
        return np.array([u * k / S, FLOOR - (low - v) * k / S])
    beside = max(q[0] for (n, _), q in zip(names, px) if n in cage.points and n[0] != "a" and -m.row("waist") < q[1] < -y)
    region = lambda i, name, color, tint: {"id": i, "name": name, "color": color, "tintable": tint}
    regions = 2 * cage.regions if cage.regions else ["suit" if part == "hips" else "skin" for part in parts]
    # [paint]: `skin <colour>`, `suit <colour> <row>` (the underwear starts at the row),
    # `region <id> <name> <colour> <corner>` (the facets round a corner)
    # `smooth <degrees>` (facets that turn less than this shade as one, as on the face)
    extra, smooth, look = [], 70 if cage.regions else 0, {v[0]: v[1:] for v in paint if v[0] != "region"}
    rgb = lambda text: np.array([int(text[i:i + 2], 16) for i in (1, 3, 5)], float)
    drawn = OWN.parent / "face.txt"             # a face that was edited by hand
    text = drawn.read_text("utf8") if drawn.exists() else None
    if laid:
        skin, suit = rgb(look["skin"][0]), rgb(look["suit"][0])
    elif hidden:
        skin, suit = outline.skin_colour(), rgb(PLAIN)
        if not text and not human:
            import face_trace
            text = face_trace.text(outline.see, skin, smooth or any(v[0] == "smooth" for v in paint), m, not cage.regions)
            (OUT / "face.txt").write_text(text, "utf8")
    else:
        skin, suit = colours(pictures["front"], m)
    if human and not drawn.exists():
        import face_photo
        from body import outline_of
        near = np.array([part == "head" and not any(names[q][0] in cage.ear for q in f) for f, part in zip(faces, parts) for _ in range(len(f) - 2)])
        rows = np.arange(np.ceil(m.crown) + 2, m.row("chin") - 1)
        way = np.cross(px[tris[:, 1]] - px[tris[:, 0]], px[tris[:, 2]] - px[tris[:, 0]])
        ahead = near & (way[:, 2] > .3 * np.linalg.norm(way, axis=1)) & (px[tris][:, :, 2].mean(1) > .4 * (m.row("chin") - m.row("iris")))
        image, centre, size = face_photo.image(outline.see, m, skin, (rows, outline_of(px, tris[near], 0, 1, -rows)[:, 1]), outline_of(px, tris[ahead], 0, 1, -rows)[:, 1])
    elif text:
        import face_paint
        image, centre, size = face_paint.image(text, m.zero, fit.turns(half, cage) if cage.regions and hidden else None)
    else:
        image, centre, size = face_image(pictures["front"], m, skin)
    if paint:
        smooth = float(look.get("smooth", [0])[0])
        top = [fit.row(float(v)) for v in look["suit"][1:]]
        # `suit <colour> <row> [<row at the back>]`, `bare <corner> ...` (it leaves the facets round them free)
        limit = lambda f: top[-1 if px[f, 2].mean() < 0 else 0]
        regions = ["suit" if part == "torso" and all(-px[i, 1] >= limit(f) for i in f) else r
                   for r, f, part in zip(regions, faces, parts)]
        if "band" in look:      # `band <row> <row>`: a top of the same cloth, where the belly is free
            lo, hi = (fit.row(float(v)) for v in look["band"])
            regions = ["suit" if part == "torso" and all(lo <= -px[i, 1] <= hi for i in f) else r for r, f, part in zip(regions, faces, parts)]
        belly = outline.belly() if hidden and not laid else None
        if belly:
            regions = ["skin" if part == "torso" and all(belly[0] - 4 <= -px[i, 1] <= belly[1] + 4 for i in f) else r
                       for r, f, part in zip(regions, faces, parts)]
        bare = set(look.get("bare", []))
        regions = ["skin" if any(names[q][0] in bare for q in f) else r for r, f in zip(regions, faces)]
        for _, i, title, color, corner in (v for v in paint if v[0] == "region"):
            regions = [i if any(names[q][0] == corner for q in f) else r for r, f in zip(regions, faces)]
            shade = rgb(color)
            if not laid:        # the ears' own, else as much darker as on the skin it was read with
                seen = outline.ear_colour() if hidden else None
                shade = seen if seen is not None else np.clip(shade / rgb(look["skin"][0]) * skin, 0, 255)
            extra.append(region(i, title, hex_color(shade), False))
    (OUT / "face.png").write_bytes(image)
    face = f"{NAME}_face_{hashlib.md5(image).hexdigest()[:8]}"     # LowPoly Studio keeps a picture it has seen under its name
    project = {
        "format": "lowpoly-studio-project", "version": 1, "units": "meter", "upAxis": "Y",
        "settings": {"flatShading": smooth == 0, "smoothAngle": smooth, "mirrorX": True,
                     "characterHeight": data["height"], "palette": True},
        "regions": [region("skin", "Skin", hex_color(skin), True), region("suit", "Underwear", hex_color(suit), False),
                    region("hair", "Hair", "#5a3d2b", True), region("cloth_primary", "Cloth.Primary", "#3d6bb0", True),
                    region("cloth_secondary", "Cloth.Secondary", "#c9a227", True),
                    region("leather", "Leather", "#6b4a2e", False), region("metal", "Metal", "#9aa3ad", False), *extra],
        "objects": [{"id": 1, "name": "Body", "color": "#cccccc", "position": [0, 0, 0],
                     "rotation": [0, 0, 0], "scale": [1, 1, 1],
                     "mesh": {"positions": p.ravel().tolist(), "faces": faces, "regions": regions},
                     "skin": {"cuts": cuts(p, part_of, max(mark("shoulder")[0], (beside + 1.5) * k / S), mark)},
                     "decal": {"image": face, "center": [0, round((low - centre[1]) * k, 6)],
                               "size": [round(v * k, 6) for v in size], "region": "skin"}}],
        "images": {face: "data:image/png;base64," + base64.b64encode(image).decode()}}
    path = OUT / f"{NAME}.lowpoly.json"
    path.write_text(json.dumps(project), "utf8")
    print(f"   {path.name} written")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
