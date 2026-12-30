"""Hair from the lines marked on its picture: out/<id>/<id>_<style>.lowpoly.json.

    python hair.py --character <id> [--style ponytail]      (after make_character.py)

characters/<id>/hair/<style>/marks.json (web/hair.html) holds the lines. Each view
gives two of the three coordinates; they meet in the head's frame (see subject.py):
x from the middle, column of the side view, row. What a line's other view does not
tell comes from the volume the other lines make. Made of: a cap from the hairline
up to the tie, locks of the fringe, wisps, a tie, and a tail with its own locks.
Every piece is a closed surface.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import checks
import hair_paint
from body import triangles
from subject import CHARACTER_DIR, DATA, FLOOR, FRONT_X, NAME, OUT, SCALE as S, SIDE_Z, to_frame

STYLE = sys.argv[sys.argv.index("--style") + 1] if "--style" in sys.argv else "ponytail"
D = json.loads((CHARACTER_DIR / "hair" / STYLE / "marks.json").read_text("utf8"))
COLORS = {"hair": "#80594f", "hair_tie": "#5d3c3c", **D.get("colors", {})}
# Pieces that swing in the game; the rest rides the head (docs/character-assets.md)
SWINGS = ("tail", "tail lock")
CENTRE = np.array([0, 660, 140], float)     # inside every skull: the frame is fitted to the head
BUDGET = 5000                               # triangles of the whole character
AROUND = 22                                 # points round the cap


def metres(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0] * S, (FLOOR - p[..., 2]) * S, (p[..., 1] - SIDE_Z) * S], -1)


def frame(p):
    return np.stack([p[..., 0] / S, p[..., 2] / S + SIDE_Z, FLOOR - p[..., 1] / S], -1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ------------------------------------------------------------------ the lines, in the frame

def placed(view):
    """The hair picture's pixels -> (x or side column, row), and the scale of widths.
    The same fit as in web/hair.js: the head's points marked on both pictures."""
    v, slot = D["views"][view], "side" if view == "side" else "front"
    flip = {"back": -1, "front": 1}.get(view) or v["facing"] * DATA["views"]["side"].get("facing", 1)
    pairs = [(DATA["points"][n][s], xy) for (n, s), xy in ((k.split("."), p) for k, p in v["anchors"].items())
             if s in DATA["points"].get(n, {})]
    a, b = (np.array(q, float) for q in zip(*pairs))
    a = a * (flip, 1)
    ma, mb = a.mean(0), b.mean(0)
    k = ((a - ma) * (b - mb)).sum() / ((a - ma) ** 2).sum()

    def to(p):
        q = to_frame(slot, ((np.asarray(p, float) - mb) / k + ma) * (flip, 1))
        return q - (0 if view == "side" else FRONT_X, 0)
    return to, abs(np.diff(to([[0, 0], [0, 1]])[:, 1])[0])


VIEW = {v: placed(v) for v in D["views"]}
LINES = []
for _line in D["lines"]:
    _q = {"kind": _line["kind"], "id": _line["id"]}
    for _v, (_to, _k) in VIEW.items():
        if _v in _line:
            _p = np.array(_line[_v], float)
            _q[_v] = np.column_stack([_to(_p[:, :2]), _p[:, 2:] * _k])
    LINES.append(_q)


def of(*kinds):
    return [q for q in LINES if q["kind"] in kinds]


def curve(q, steps=16, closed=False):
    """The curve drawn on the page: Catmull-Rom through the points, widths straight between them."""
    q = np.asarray(q, float)
    e = np.concatenate([q[-1:], q, q[:2]]) if closed else np.concatenate([2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]])
    f = np.arange(steps)[:, None] / steps
    out = []
    for i in range(len(q) if closed else len(q) - 1):
        a, b, c, d = e[i:i + 4]
        p = b + f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a))) / 2
        p[:, 2:] = (b + f * (c - b))[:, 2:]
        out.append(p)
    return np.concatenate([*out, *([] if closed else [q[-1:]])])


def along(q, t):
    """Points of a dense curve at shares t of its length."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1))])
    return np.stack([np.interp(np.asarray(t) * s[-1], s, q[:, i]) for i in range(q.shape[1])], -1)


def outline(q):
    """A lock's outline in its view."""
    t = unit(np.gradient(q[:, :2], axis=0))
    side = np.stack([-t[:, 1], t[:, 0]], -1) * q[:, 2:] / 2
    return np.concatenate([q[:, :2] + side, (q[:, :2] - side)[::-1]])


def extent(polygons, rows):
    """Smallest and largest coordinate of closed outlines per row; nan where there is nothing."""
    low, high = np.full(len(rows), np.inf), np.full(len(rows), -np.inf)
    for p in polygons:
        a, b = p, np.roll(p, -1, 0)
        for i, r in enumerate(rows):
            hit = (a[:, 1] - r) * (b[:, 1] - r) <= 0
            hit &= a[:, 1] != b[:, 1]
            if hit.any():
                t = (r - a[hit, 1]) / (b[hit, 1] - a[hit, 1])
                x = a[hit, 0] + t * (b[hit, 0] - a[hit, 0])
                low[i], high[i] = min(low[i], x.min()), max(high[i], x.max())
    low[~np.isfinite(low)], high[~np.isfinite(high)] = np.nan, np.nan
    return low, high


def filled(rows, v):
    good = np.isfinite(v)
    return np.interp(rows, rows[good], v[good])


# ------------------------------------------------------------------ pieces

class Hair:
    def __init__(self, rows):
        self.rows = rows        # points along a lock
        self.unlevel = lambda r: r      # a row -> where the back view shows it
        self.points, self.faces, self.regions, self.parts, self.loose = [], [], [], [], []
        self.uvs, self.charts, self.chart_of = [], [], []       # corners on a chart; the charts; each face's

    def add(self, p, faces, uv, chart, name, region="hair"):
        """A closed piece in frame coordinates; turned right side out. Returns its triangles in the frame."""
        n = sum(len(q) for q in self.points)
        q = metres(p)
        t = triangles(faces)
        volume = (q[t[:, 0]] * np.cross(q[t[:, 1]], q[t[:, 2]])).sum()
        faces, uv = ([list(f) if volume > 0 else list(f)[::-1] for f in k] for k in (faces, uv))
        self.points.append(q)
        self.faces += [[i + n for i in f] for f in faces]
        self.uvs += uv
        self.chart_of += [len(self.charts)] * len(faces)
        self.charts.append({**chart, "loose": name in SWINGS})
        self.regions += [region] * len(faces)
        self.loose += [name in SWINGS] * len(faces)
        self.parts.append((name, len(triangles(faces)), checks.topology(triangles(faces))))
        return np.asarray(p)[t]


def loft(rings, tip=None, root=None, across=None, inner=False):
    """Points and faces through closed rings of equal size, ends closed by a point; and where the
    corners lie on the piece's chart (hair_paint.py): u by `across`, a pair for each side of a ring,
    v by the length. inner: the root is out of sight, v starts at the first ring."""
    n, p = len(rings[0]), np.concatenate(rings)
    across = across or [(i / n, (i + 1) / n) for i in range(n)]
    middle = [np.mean(q, 0) for q in rings]
    middle = [middle[0] if root is None or inner else np.asarray(root), *middle, middle[-1] if tip is None else np.asarray(tip)]
    v = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))])
    v = v / v[-1]
    f, uv = [], []
    for r in range(len(rings) - 1):
        for i, (a, b) in enumerate(across):
            f.append([r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i])
            uv.append([(a, v[r + 1]), (b, v[r + 1]), (b, v[r + 2]), (a, v[r + 2])])
    for end, ring, at in ((root, 0, 0), (tip, len(rings) - 1, -1)):
        if end is not None:
            p = np.concatenate([p, [end]])
            for i, (a, b) in enumerate(across):
                t = [ring * n + i, ring * n + (i + 1) % n, len(p) - 1]
                q = [(a, v[ring + 1]), (b, v[ring + 1]), ((a + b) / 2, v[at])]
                f.append(t[::-1] if ring == 0 else t)
                uv.append(q[::-1] if ring == 0 else q)
    return p, f, uv, v


def cast(tris, origin, direction, last=True):
    """How far along each ray the last (or first) triangle is hit; nan where none is."""
    a, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    out = np.full(len(direction), np.nan)
    for i, (o, d) in enumerate(zip(np.broadcast_to(origin, direction.shape), direction)):
        h = np.cross(d, e2)
        det = (e1 * h).sum(1)
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        s = o - a
        u = (s * h).sum(1) / det
        q = np.cross(s, e1)
        w = (q @ d) / det
        t = (e2 * q).sum(1) / det
        hit = (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6) & (t > 0)
        if hit.any():
            out[i] = t[hit].max() if last else t[hit].min()
    return out


def bare():
    """The bare head's triangles in the frame, and how many triangles the whole body has."""
    m = json.loads((OUT / f"{NAME}.lowpoly.json").read_text("utf8"))["objects"][0]["mesh"]
    p, t = frame(np.array(m["positions"], float).reshape(-1, 3)), triangles(m["faces"])
    q = p[t]        # without the shoulders and arms
    return q[(q[:, :, 2] < 330).all(1) & (np.abs(q[:, :, 0]) < 130).all(1)], len(t)


# ------------------------------------------------------------------ the cap and the tie

def skull():
    """The skull's triangles in the frame: the head without its ears."""
    lines = [q.split() for q in (OUT / "skull.obj").read_text("utf8").splitlines()]
    p = np.array([q[1:4] for q in lines if q and q[0] == "v"], float)
    return frame(p)[triangles([[int(i.split("/")[0]) - 1 for i in q[1:]] for q in lines if q and q[0] == "f"])]


class Tie:
    """An oval between head and tail, from its line in the side view."""
    def __init__(self):
        q = of("tie")[0]
        s = q["side"]
        ends = s[[0, -1], :2]
        self.at = np.array([0, *ends.mean(0)])
        up = ends[0] - ends[1]                      # from the lower to the upper end
        self.half = np.array([0, np.linalg.norm(up) / 2])
        self.half[0] = max(self.half[1] * 0.75, abs(np.diff(q["front"][[0, -1], 0])[0]) / 2 if "front" in q else 0)
        self.up = np.array([0, *unit(up)])
        out = np.array([up[1], -up[0]])             # square to it, away from the head
        self.along = np.array([0, *unit(out * np.sign(out @ (self.at[1:] - CENTRE[1:])))])
        self.band = s[:, 2].mean() / 2

    def ring(self, n, scale=1.0, shift=0.0):
        """Numbered like the hairline: from the front over +x."""
        a = 2 * np.pi * np.arange(n) / n
        up = self.up * np.sign(self.up @ (0, 1, -1))
        return (self.at + self.along * shift + np.outer(np.sin(a) * self.half[0] * scale, (1, 0, 0))
                + np.outer(np.cos(a) * self.half[1] * scale, up))


def on_volume(section, direction, top):
    """Where a ray from the centre leaves a volume given by (half width, back, front) per row."""
    lo, hi = np.zeros(len(direction)), np.full(len(direction), 260.0)
    for _ in range(40):
        m = (lo + hi) / 2
        q = CENTRE + direction * m[:, None]
        w, b, f = section(q[:, 2])
        z = (q[:, 1] - (b + f) / 2) / ((f - b) / 2)
        inside = (np.abs(q[:, 0] / w) ** 2.15 + np.abs(z) ** 2.15 < 1) & (q[:, 2] > top)
        lo, hi = np.where(inside, m, lo), np.where(inside, hi, m)
    return lo


def hairline(head):
    """AROUND points on the skull (without the ears), from the middle of the forehead over +x and back."""
    q, half = of("hairline")[0], []
    v = curve(q["front"])
    m = v[:, 0] >= 0
    half.append(np.column_stack([v[m, 0], np.full(m.sum(), 2000.0), v[m, 1]]))          # x, column, row
    s = curve(q["side"])
    half.append(np.column_stack([np.full(len(s), 2000.0), s]))
    v = curve(q["back"])
    v = v[v[:, 0] >= 0]
    half.append(np.column_stack([v[:, 0], np.full(len(v), -2000.0), v[:, 1]])[np.argsort(-v[:, 0])])
    hit = []
    for part, d in zip(half, ((0, -1, 0), (-1, 0, 0), (0, 1, 0))):
        t = cast(head, part, np.tile(np.array(d, float), (len(part), 1)), last=False)
        hit.append((part + np.array(d) * t[:, None])[np.isfinite(t)])
    # The side view's line starts where the front view's ends, the back view's where the side's ends
    for i in (1, 2):
        turn = [np.arctan2(h[:, 0], h[:, 1] - CENTRE[1]) for h in (hit[i - 1][-1:], hit[i])]
        hit[i] = hit[i][turn[1] > turn[0]]
    line = np.concatenate(hit)
    line[0, 0] = line[-1, 0] = 0
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    t = np.linspace(0, s[-1], AROUND // 2 + 1)
    line = np.stack([np.interp(t, s, line[:, i]) for i in range(3)], -1)
    return np.concatenate([line, line[-2:0:-1] * (-1, 1, 1)])


def cap(hair, tie):
    area = of("cap")[0]
    flat = {v: curve(area[v], closed=True) for v in ("front", "side", "back") if v in area}
    top = flat["side"][:, 1].min()
    for v in flat:          # the drawings differ a little in the height of the crown: the side view's holds
        r, own = flat[v][:, 1], flat[v][:, 1].min()
        flat[v][:, 1] = np.where(r < CENTRE[2], CENTRE[2] + (r - CENTRE[2]) * (CENTRE[2] - top) / (CENTRE[2] - own), r)
    rows = np.linspace(top, max(p[:, 1].max() for p in flat.values()), 60)
    wide = [filled(rows, (h - l) / 2) for l, h in (extent([flat[v]], rows) for v in ("front", "back") if v in flat)]
    b, f = (filled(rows, q) for q in extent([flat["side"]], rows))
    table = np.maximum(np.mean(wide, 0), 1), b, np.maximum(f, b + 2)
    section = lambda r: [np.interp(r, rows, q) for q in table]
    bone = skull()
    ring = hairline(bone)
    n = len(ring)
    start, goal = ring - CENTRE, tie.ring(n, 0.9, 2) - CENTRE
    a, b = unit(start), unit(goal)
    angle = np.arccos(np.clip((a * b).sum(1), -1, 1))[:, None]
    # A little under the skin, so that no gap shows along the hairline
    rings = [CENTRE + start * 0.97]
    for t in (0.05, 0.2, 0.42, 0.64, 0.84):
        d = unit((np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle))
        far = on_volume(section, d, top)
        rise = np.sin(np.pi / 2 * min(1, t / 0.32))         # softly from the skin to the full volume
        r = np.linalg.norm(start, axis=1) * (1 - rise) + far * rise
        r += np.where(np.arange(n) % 2 == 0, 1.5, -4.5) * np.sin(np.pi * t) ** 0.5      # combed ridges
        r = np.maximum(r, np.nan_to_num(cast(bone, CENTRE, d), nan=0) + 3.5)
        rings.append(CENTRE + d * r[:, None])
    rings.append(CENTRE + goal)
    half = n // 2           # both sides of the head share one half of the picture
    p, f, uv, v = loft(rings, tip=tie.at, root=CENTRE, inner=True,
                       across=[(k / half, (k + 1) / half) if k < half else ((n - k) / half, (n - k - 1) / half) for k in range(n)])
    grid = np.array([*(q[:half + 1] for q in rings), np.tile(tie.at, (half + 1, 1))])
    return hair.add(p, f, uv, {"kind": "cap", "grid": grid, "v": v[1:], "out": unit(grid - CENTRE)}, "cap")


# ------------------------------------------------------------------ locks on the head

def strand(q, w, out, name, hair, thick=0.22, up=0.5, sides=3):
    """A lock pointed at both ends: flat below, a ridge above (sides 3), or a diamond (4).
    q: centre line; w: width; out: outward; thick: height over width, or one per point."""
    t = unit(np.gradient(q, axis=0))
    out = unit(out - (out * t).sum(1, keepdims=True) * t)
    across = np.cross(t, out)
    h = (np.broadcast_to(thick, w.shape) * w)[:, None]
    l, r, o = q - across * w[:, None] / 2, q + across * w[:, None] / 2, q + out * h * up * 2
    rings = [[l[i], o[i], r[i]] + ([q[i] - out[i] * h[i] * (1 - up) * 2] if sides == 4 else []) for i in range(1, len(q) - 1)]
    # The hidden faces show the same picture, seen through
    p, f, uv, v = loft([np.array(k) for k in rings], tip=q[-1], root=q[0], across=[(0, 0.5), (0.5, 1), *([(1, 0)] if sides == 3 else [(1, 0.5), (0.5, 0)])])
    grid = np.array([np.tile(q[0], (3, 1)), *(k[:3] for k in rings), np.tile(q[-1], (3, 1))])
    hair.add(p, f, uv, {"kind": "lock", "grid": grid, "v": v, "out": np.repeat(out[:, None], 3, 1), "unlevel": hair.unlevel}, name)


def width_of(across, tangent, seen):
    """The width whose projections fit the ones marked: `seen` = [(axis looked along, width)]."""
    top = low = 1e-9
    for axis, w in seen:
        flat = np.delete(np.arange(3), axis)
        t, a = unit(tangent[:, flat]), across[:, flat]
        p = np.abs(a[:, 0] * t[:, 1] - a[:, 1] * t[:, 0])
        top, low = top + w * p, low + p * p
    return top / np.maximum(low, 0.3)


def fringe(hair, tris):
    """Fringe, side locks and wisps: x and row from the front, depth from the side view,
    over a sheet that closes the fringe down to where its locks part."""
    share = np.linspace(0, 1, 24)
    drawn = {q["id"]: {v: along(curve(q[v]), share) for v in ("front", "side") if v in q}
             for q in of("bang", "side", "wisp")}
    both = {k: [drawn[q["id"]] for q in of(*k) if len(drawn[q["id"]]) == 2] for k in (("bang", "side"), ("wisp",))}
    facing = -D["views"]["side"]["facing"]          # which side of the head the side view shows

    def depth(kinds, f):
        """Side column and width of a line seen from the front only: between those of the lines seen
        in both views that hang nearest to it, by the distance from the middle; both sides alike."""
        reach = lambda q: np.abs(q[8:20, 0].mean())
        if not both[kinds]:     # drawn in no other view: along the front of the head
            t = cast(tris, f[:, [0, 0, 1]] * (1, 0, 1) + (0, 2000, 0), np.tile([0.0, -1.0, 0.0], (24, 1)), last=False)
            good = np.isfinite(t)
            z = 2003 - np.interp(share, share[good], t[good]) if good.any() else np.full(24, CENTRE[1])
            return np.column_stack([z, f[:, 2]])
        known = sorted(both[kinds], key=lambda o: reach(o["front"]))
        at = np.interp(reach(f), [reach(o["front"]) for o in known], np.arange(len(known)))
        a, b = known[int(at)]["side"], known[min(int(at) + 1, len(known) - 1)]["side"]
        return (a + (b - a) * (at % 1))[:, [0, 2]]

    def beside(z, r, sign):
        """On the outside of what is there already, seen from the side."""
        o = np.column_stack([np.full(len(z), sign * 400.0), z, r])
        t = cast(tris, o, np.tile([-float(sign), 0, 0], (len(z), 1)), last=False)
        good = np.isfinite(t)
        return sign * (400 - np.interp(np.arange(len(z)), np.nonzero(good)[0], t[good]) + 3)

    def smooth(v):
        """Never less than v, and without its corners."""
        return np.maximum(v, np.convolve(np.pad(v, 2, "edge"), [0.1, 0.2, 0.4, 0.2, 0.1], "valid"))

    path, seen = {}, {}
    for number, q in enumerate(of("bang", "side", "wisp")):
        name, wisp = q["id"], q["kind"] == "wisp"
        f, s = drawn[name].get("front"), drawn[name].get("side")
        if f is None:
            p = np.column_stack([beside(s[:, 0], s[:, 1], facing), s[:, 0], s[:, 1]])
            seen[name] = [(0, s[:, 2])]
        else:
            z = s[:, [0, 2]] if s is not None else depth(("wisp",) if wisp else ("bang", "side"), f)
            p = np.column_stack([f[:, 0], z[:, 0], f[:, 1]])
            seen[name] = [(1, f[:, 2]), (0, z[:, 1])]
            if wisp:        # it comes out from under the hair above
                p += np.clip(1 - share / 0.2, 0, 1)[:, None] * (0, -6, -24)
        # Never inside the head or the cap: forward as far as that will do, which the front view
        # does not show, then outward. The root itself is tucked in.
        over = 3 if wisp else 4.5 + 1.5 * (number % 3)
        if f is not None:
            t = cast(tris, p * (1, 0, 1) + (0, 2000, 0), np.tile([0.0, -1.0, 0.0], (24, 1)), last=False)
            lift = np.nan_to_num(2000 - t + over - p[:, 1], nan=0)
            p[:, 1] += smooth(np.where(lift < (25 if q["kind"] == "bang" else 13), np.maximum(lift, 0), 0)) * np.clip(share / 0.12, 0, 1)
        d = p - CENTRE
        far = np.linalg.norm(d, axis=1)
        need = np.nan_to_num(cast(tris, CENTRE, unit(d)), nan=0) + over * 0.8
        push = smooth(np.maximum(need - far, 0)) * np.clip(share / 0.12, 0, 1)
        p = p + unit(d) * push[:, None]
        p[0] = CENTRE + unit(d[:1])[0] * (need[0] - 8)
        path[name] = p

    # The sheet: a column under every lock and one between, each as long as the hair is closed there
    row = sorted((q["id"] for q in of("bang") if "front" in q), key=lambda k: path[k][14, 0])
    for sign in (-1, 1):        # and the nearest side lock at each end
        ends = [q["id"] for q in of("side") if "front" in q and path[q["id"]][14, 0] * sign > 0]
        if ends:
            row.insert(len(row) if sign > 0 else 0, min(ends, key=lambda k: abs(path[k][14, 0])))
    columns, facings = [], {}
    middle = [CENTRE + (path[k] - CENTRE) * (1 - 3.5 / np.linalg.norm(path[k] - CENTRE, axis=1, keepdims=True)) for k in row]
    for i, k in enumerate(row):
        a, b = middle[max(i - 1, 0)], middle[min(i + 1, len(row) - 1)]
        t = unit(np.gradient(path[k], axis=0))
        n = unit(np.cross(b - a, t) + 1e-6 * (path[k] - CENTRE))
        facings[k] = n * np.sign((n * (path[k] - CENTRE)).sum(1, keepdims=True))
        columns.append((middle[i], 0.8))
        if i + 1 < len(row):
            f, g = (drawn[m]["front"] for m in (k, row[i + 1]))
            apart = np.linalg.norm(f[:, :2] - g[:, :2], axis=1) > 0.55 * (f[:, 2] + g[:, 2])
            apart &= share > 0.3
            columns.append(((middle[i] + middle[i + 1]) / 2, min(0.8, share[apart.argmax()] if apart.any() else 0.8)))
    if len(columns) > 2:
        m, down = len(columns), (0.12, 0.36, 0.66, 1.0)
        top = [np.array([[np.interp(t * e, share, p[:, c]) for c in range(3)] for p, e in columns]) for t in down]
        under = [CENTRE + (q - CENTRE) * 0.965 for q in (top[0], top[-1])]
        p = np.concatenate(top + under)
        grid = [0, 1, 2, 3, 5, 4]       # over the top, round the lower edge, and back up inside
        loops = [[g * m + i for g in grid] for i in range(m)]
        f = [[a[g], b[g], b[(g + 1) % 6], a[(g + 1) % 6]] for a, b in zip(loops, loops[1:]) for g in range(6)]
        at = lambda i, g: (i / (m - 1), (0, 1, 2, 3, 3, 0)[g] / 3)
        uv = [[at(i, g), at(i + 1, g), at(i + 1, (g + 1) % 6), at(i, (g + 1) % 6)] for i in range(m - 1) for g in range(6)]
        uv += [[at(0, g) for g in range(6)], [at(m - 1, g) for g in range(6)][::-1]]
        grid = np.array(top)
        hair.add(p, f + [loops[0], loops[-1][::-1]], uv,
                 {"kind": "sheet", "grid": grid, "v": np.linspace(0, 1, 4), "out": unit(grid - CENTRE)}, "fringe")

    for q in of("bang", "side", "wisp"):
        name, wisp = q["id"], q["kind"] == "wisp"
        p, k = path[name], max(hair.rows - 1, 5)
        at = np.linspace(0, 1, k) ** (1.0 if wisp else 0.92)
        length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        take = lambda v: np.stack([np.interp(at * length[-1], length, c) for c in np.atleast_2d(v.T)], -1)
        c = take(p)
        out = take(facings[name]) if name in facings else unit((c - CENTRE) * ((1, 0.6, 0) if wisp else (1, 1, 0.45)))
        t = unit(np.gradient(c, axis=0))
        out = unit(out - (out * t).sum(1, keepdims=True) * t)
        w = width_of(np.cross(t, out), t, [(a, take(v)[:, 0]) for a, v in seen[name]])
        w = np.maximum(w, 7 * np.sin(np.pi * at))       # nothing thinner than can be seen in the game
        strand(c, w, out, "wisp" if wisp else "fringe", hair, 0.3 if wisp else 0.2)


# ------------------------------------------------------------------ the tail

class Tail:
    """The tail's body: its course and depth from the side view, its width from the others."""
    def __init__(self, tie):
        q = of("tail")[0]
        self.q = s = curve(q["side"])
        s[:, 1] = np.maximum(s[:, 1], -200)
        low = outline(s)[:, 1].min()
        self.rows = {"side": (low, s[-1, 1])}
        self.half = tie.half
        self.peak = int(s[:, 1].argmin())
        self.back = None
        if "back" in q:
            b = curve(q["back"])
            self.rows["back"] = (b[0, 1], b[-1, 1])     # the pictures may differ in the tail's length
            b[:, 1] = self.level(b[:, 1])
            if "front" in q:        # over the head the front view shows it too, often wider
                f = curve(q["front"])
                f[:, 1] += low - f[0, 1]
                share = 0.6 * np.clip((f[-1, 1] + 40 - b[:, 1]) / 40, 0, 1)
                b[:, 2] = b[:, 2] * (1 - share) + np.interp(b[:, 1], f[:, 1], f[:, 2]) * share
            self.back = b
        s0 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1))])
        self.share, self.length = s0 / s0[-1], s0[-1]

    def level(self, r):
        """A row of the back view, moved to where the side view has it."""
        (a, b), (c, d) = self.rows["back"], self.rows["side"]
        return c + (np.asarray(r) - a) * (d - c) / (b - a)

    def unlevel(self, r):
        if "back" not in self.rows:
            return r
        (a, b), (c, d) = self.rows["back"], self.rows["side"]
        return a + (np.asarray(r) - c) * (b - a) / (d - c)

    def at(self, t):
        """Middle, outward direction, half width and half depth at shares t of the length."""
        t = np.atleast_1d(np.clip(t, 0, 1))
        i = [np.interp(t, self.share, self.q[:, k]) for k in range(3)]
        e, b = (np.stack([np.interp(np.clip(t + o, 0, 1), self.share, self.q[:, k]) for k in (0, 1)], -1) for o in (0.015, -0.015))
        way = unit(e - b)
        out = np.column_stack([0 * t, way[:, 1], -way[:, 0]])
        if self.back is None:
            x, w = 0 * t, i[2] / 2 * 1.3
        else:
            rows = np.maximum.accumulate(self.back[:, 1]) + np.arange(len(self.back)) * 1e-6
            x, w = np.interp(i[1], rows, self.back[:, 0]), np.interp(i[1], rows, self.back[:, 2]) / 2
        # From the tie up to the peak it opens from the tie's size
        rise = np.clip(t / self.share[self.peak] - 0.25, 0, 0.75) / 0.75 if self.peak else 1 + 0 * t
        x, w = x * rise, self.half[0] * (1 - rise) + w * rise
        return np.column_stack([x, i[0], i[1]]), out, w, np.maximum(i[2] / 2, self.half[1] * 0.95 * (1 - rise))

    def surface(self, t, degrees, over=1.0):
        q, out, w, h = self.at(t)
        a = np.radians(degrees)
        return q + (np.sin(a) * w * over)[:, None] * (1, 0, 0) + out * (np.cos(a) * h * over)[:, None]

    def share_at(self, r):
        """Share of the length where the hanging part passes a row."""
        rows = np.maximum.accumulate(self.q[self.peak:, 1]) + np.arange(len(self.q) - self.peak) * 1e-6
        return np.interp(r, rows, self.share[self.peak:])


def tail(hair, tie):
    body, n = Tail(tie), 12
    rows = [0, 0.04, 0.08, 0.12, 0.165, 0.22, 0.3, 0.41, 0.53, 0.66, 0.78, 0.89]
    ridge = np.where(np.arange(n) % 2 == 0, 1.02, 0.92)
    rings = [np.concatenate([body.surface(t, 360 * k / n, ridge[k]) for k in range(n)]) for t in rows]
    # The root is the cap's last point: the point they share is where the tail swings from
    hair.unlevel = body.unlevel
    end = body.at(1)[0][0]
    rings = [np.roll(q, n // 2, 0) for q in rings]      # the picture's seam toward the head
    p, f, uv, v = loft(rings, tip=end, root=tie.at)
    shown = [np.concatenate([q, q[:1]]) for q in rings]
    grid = np.array([np.tile(tie.at, (n + 1, 1)), *shown, np.tile(end, (n + 1, 1))])
    out = np.array([unit(q - q[:-1].mean(0)) for q in shown])
    hair.add(p, f, uv, {"kind": "tail", "grid": grid, "v": v, "out": np.concatenate([out[:1], out, out[-1:]]), "unlevel": body.unlevel,
                        "not_from": ("front",), "shade": (0.5, 0.6, 0.75, 0.92, 1, 1, 1, 1, 1, 0.92, 0.75, 0.6, 0.5)}, "tail")
    facing = -D["views"]["side"]["facing"]
    share = np.linspace(0, 1, 24)
    for lock in of("lock"):
        s = along(curve(lock["side"]), share) if "side" in lock else None
        b = along(curve(lock["back"]), share) if "back" in lock else None
        if b is not None:
            b[:, 1] = body.level(b[:, 1])
        if s is not None and b is not None:
            p, w, h = np.column_stack([b[:, 0], s[:, 0], s[:, 1]]), b[:, 2], s[:, 2]
        elif s is not None:         # seen from the side only: on that side of the tail
            c, _, wide, _ = body.at(body.share_at(s[:, 1]))
            p, w, h = np.column_stack([c[:, 0] + facing * wide * 0.45, s[:, 0], s[:, 1]]), s[:, 2] * 0.7, s[:, 2]
        else:                       # from behind only: on the tail's outer face
            c, _, wide, deep = body.at(body.share_at(b[:, 1]))
            u = np.clip((b[:, 0] - c[:, 0]) / wide, -0.97, 0.97)
            p, w, h = np.column_stack([b[:, 0], c[:, 1] - deep * np.sqrt(1 - u * u) - 1, b[:, 1]]), b[:, 2], b[:, 2] * 0.45
        # What is drawn is mostly the end of a lock: it goes on up the tail's surface, thinner and
        # thinner, for as long again, and sinks in there
        t0 = float(body.share_at(p[0, 2]))
        c, _, wide, deep = (v[0] for v in body.at(t0))
        side = np.array([(p[0, 0] - c[0]) / wide, (c[1] - p[0, 1]) / deep])
        length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / body.length
        up = np.linspace(0, 1, 13)[:-1]                             # from the new root to the drawn one
        t1 = max(t0 - max(length, 0.25), body.share[body.peak] + 0.02)
        c, _, wide, deep = body.at(t1 + (t0 - t1) * up)
        r = np.interp(up, [0, 0.35, 1], [0.8, 1.0, 1.0])[:, None] * (1 - up[:, None]) * unit(side) + up[:, None] * side
        if t0 - t1 > 0.04:
            rise = np.sin(np.pi / 2 * up)
            p = np.concatenate([np.column_stack([c[:, 0] + r[:, 0] * wide, c[:, 1] - r[:, 1] * deep, c[:, 2]]), p])
            top = max(w[0], 0.8 * w.max()), max(h[0], 0.8 * h.max())
            w, h = (np.concatenate([k * rise, np.maximum(v, k * np.clip(1 - share / 0.3, 0, 1))]) for v, k in ((w, top[0]), (h, top[1])))
        length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        at = np.linspace(0, 1, hair.rows) ** 0.8 * length[-1]               # more rows where it curls
        take = lambda v: np.interp(at, length, v)
        q = np.stack([take(p[:, i]) for i in range(3)], -1)
        t = unit(np.gradient(q, axis=0))
        away = (q - body.at(body.share_at(q[:, 2]))[0]).mean(0)     # one direction, so that it does not twist
        out = np.tile(unit(away * (1, 1, 0)) + (0, -0.6, 0), (len(q), 1))
        out = unit(out - (out * t).sum(1, keepdims=True) * t)
        wide = width_of(np.cross(t, out), t, [(1, take(w))])
        wide *= 1 + 0.3 * np.sin(np.pi * at / length[-1])       # they overlap, as in the picture
        wide = np.maximum(wide, 9 * np.sin(np.pi * at / length[-1]))
        deep = np.clip(width_of(out, t, [(0, take(h))]), wide * 0.35, wide * 0.9)
        strand(q, wide, out, "tail lock", hair, deep / np.maximum(wide, 1e-6) / 2, 0.5, 4)
    rings = [tie.ring(8, k, s) for k, s in ((0.85, -1.6 * tie.band), (1.22, 0), (0.85, 1.6 * tie.band))]
    p, f, uv, v = loft(rings)
    m = 2 * 8
    f += [[m + i, m + (i + 1) % 8, (i + 1) % 8, i] for i in range(8)]
    uv += [[(i / 8, 1), ((i + 1) / 8, 1), ((i + 1) / 8, 0), (i / 8, 0)] for i in range(8)]
    grid = np.array([np.concatenate([q, q[:1]]) for q in rings])
    hair.add(p, f, uv, {"kind": "tie", "grid": grid, "v": np.linspace(0, 1, 3), "out": grid * 0 + 1,
                        "colour": [int(COLORS["hair_tie"][k:k + 2], 16) for k in (1, 3, 5)]}, "tie", "hair_tie")


def missing():
    """What the sculptor cannot do without."""
    has = lambda kind, *views: bool(of(kind)) and all(v in of(kind)[0] for v in views)
    return [text for good, text in (
        (has("hairline", "front", "side", "back"), "แนวไรผม (ทั้ง 3 ภาพ)"),
        (has("cap", "side") and (has("cap", "front") or has("cap", "back")), "พื้นที่ผมรวบ (ภาพข้าง + หน้าหรือหลัง)"),
        (has("tie", "side"), "ยางรัด (ภาพข้าง)"),
        (not of("tail") or has("tail", "side"), "หางม้า (ภาพข้าง)")) if not good]


def main():
    if missing():
        print("เส้นที่ยังขาด: " + ", ".join(missing()))
        return 2
    head, bare_tris = bare()
    tie = Tie()
    for rows in (8, 7, 6, 5):       # many locks: each one simpler, to stay within the budget
        hair = Hair(rows)
        skin = cap(hair, tie)
        fringe(hair, np.concatenate([head, skin]))
        if of("tail"):
            tail(hair, tie)
        if bare_tris + len(triangles(hair.faces)) <= BUDGET:
            break
    p, faces = np.round(np.concatenate(hair.points), 6), hair.faces
    tris = triangles(faces)
    bad = [name for name, _, t in hair.parts
           if any(t[k] for k in ("open_edges", "crowded_edges", "inconsistent_edges", "pinched_vertices"))]
    area = np.linalg.norm(np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]]), axis=1) / 2
    project = json.loads((OUT / f"{NAME}.lowpoly.json").read_text("utf8"))
    total = len(tris) + bare_tris
    ok = not bad and np.isfinite(p).all() and (area > 1e-9).all() and total <= BUDGET
    print(f"hair {'PASS' if ok else 'FAIL'}  {len(tris)} tris in {len(hair.parts)} closed pieces; whole character {total} of {BUDGET}")
    count = {}
    for name, n, _ in hair.parts:
        count[name] = count.get(name, 0) + n
    print("  ", count, " not closed:", bad, " smallest triangle", f"{area.min() * 1e6:.2f} mm2")
    back = {}
    for v, (to, _) in VIEW.items():             # a frame's point -> the hair picture's pixel
        o, x, y = to([[0, 0], [1000, 0], [0, 1000]])
        back[v] = lambda q, o=o, m=np.linalg.inv(np.array([x - o, y - o]).T / 1000): (q - o) @ m.T
    picture = hair_paint.Picture(CHARACTER_DIR / "hair" / STYLE / Path(D["image"]).name, D["samples"], back)
    COLORS["hair"] = D.get("colors", {}).get("hair", hair_paint.hexed(picture.base))
    known = {r["id"]: r for r in project["regions"]}
    for key, colour in COLORS.items():
        if key in known:
            known[key]["color"] = colour
        else:
            project["regions"].append({"id": key, "name": "".join(w.title() for w in key.split("_")),
                                       "color": colour, "tintable": key == "hair"})
    loose = np.array(hair.loose)
    for number, (name, chosen) in enumerate(((D.get("object", "Hair_01") + "_fixed", ~loose), (D.get("object", "Hair_01"), loose)), 2):
        if not chosen.any():
            continue
        kept = [faces[i] for i in np.nonzero(chosen)[0]]
        used = np.unique([i for f in kept for i in f])
        new = {int(i): n for n, i in enumerate(used)}
        # Its strands, as Texture Paint
        mine = np.nonzero(chosen)[0]
        charts = sorted({hair.chart_of[i] for i in mine})
        pixels, at, scale = hair_paint.paint([hair.charts[c] for c in charts], picture)
        at, size = dict(zip(charts, at)), hair_paint.SIZE
        # Named by what is in it: LowPoly Studio keeps a picture it has seen under its name
        data = hair_paint.png(pixels)
        key = f"{NAME}_{STYLE}_{name.lower()}_{hashlib.md5(data.encode()).hexdigest()[:8]}"
        project["images"][key] = data
        uvs = [[round(k, 6) for u, v in hair.uvs[i] for k in ((x + u * w) / size, 1 - (y + v * h) / size)]
               for i in mine for x, y, w, h in [at[hair.chart_of[i]]]]
        print(f"   {name}: {len(charts)} charts, {scale / S:.0f} pixels per metre, picture {len(project['images'][key]) * 0.75 / 1024:.0f} KB")
        project["objects"].append({
            "id": number, "name": name, "color": "#cccccc", "position": [0, 0, 0], "rotation": [0, 0, 0],
            "scale": [1, 1, 1], "bone": "Head", "category": "Hair",
            "mesh": {"positions": p[used].ravel().tolist(), "faces": [[new[i] for i in f] for f in kept],
                     "regions": [hair.regions[i] for i in mine]},
            "paint": {"image": key, "size": size, "layout": {
                "positions": p[used].ravel().tolist(), "faces": [[new[i] for i in f] for f in kept], "uvs": uvs}}})
    path = OUT / f"{NAME}_{STYLE}.lowpoly.json"
    path.write_text(json.dumps(project), "utf8")
    print(f"   {path.name} written")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
