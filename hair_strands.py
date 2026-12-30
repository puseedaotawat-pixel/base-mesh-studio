"""Hair of single locks, each traced along its two edges in the pictures: out/<id>/<id>_<style>.lowpoly.json.

    python hair_strands.py --character <id> --style <style>     (after facet.py)

hair_trace.py finds such locks by itself (hair_found.py); this one is for a hair that somebody traced by hand.
characters/<id>/hair/<style>/locks.txt holds a round base, which lies under all of it, and the locks on it, in the
pixels of the character's own picture: x from the middle (+ = right in the front view), ahead of the middle in the
side view, and the row. A lock is a closed body from its root, which sinks into the base, to its point. All of them become one closed skin in the end (hair_weld.py).

    colour <lit> <shade>
    base <sides> <row>                              below this row the base has the darker colour
        <row> <half width> <front> <back>           a ring a line, the top first
    lock <name> <front|side|back> [mirror] [shade|lit]
        <across> <row>  <across> <row>  <depth>[/<depth>] <thickness>     its two edges there, a ring a line, the root first
        <across> <row>  <depth>                                 its point

across: x in the front and back views, ahead in the side view; depth: the other one of the two; two depths: one for
each edge. `~3`: 3 further out than the base. `40^3`: towards depth 40 as seen from the middle of the head, 3 above the
hair which is written before; the last rings of such a lock may leave it with plain depths, so that its point turns up.
mirror: the same on the other side of the head. shade, lit: all of it in the one colour; otherwise what looks down is
darker.
"""
import json
import sys

import numpy as np

import checks
from cage import orient
from hair_weld import whole
from subject import CHARACTER_DIR, DATA, NAME, OUT

ACROSS = (0., .28, .72, 1.)     # where the corners of a ring lie from edge to edge,
HIGH = (0., 1., 1., 0.)         # and how high, as a share of its thickness
SINK = 1.                       # how far the inner side lies behind the edges


class Base:
    """The round body under the locks."""
    def __init__(self, rings, sides, power=.9):
        self.rings, self.sides, self.power = np.array(rings, float), sides, power

    def at(self, row):
        """Half width, front and back of the base in a row."""
        r = self.rings
        return [np.interp(row, r[:, 0], r[:, i]) for i in (1, 2, 3)]

    def depth(self, view, across, row):
        """Where the base lies under a point of a view: ahead for the front and the back, x for the side."""
        w, f, b = self.at(row)
        middle, deep = (f + b) / 2, (f - b) / 2
        n = 2 / self.power
        if view == "side":
            return w * (1 - min(abs(across - middle) / deep, 1) ** n) ** (1 / n)
        far = deep * (1 - min(abs(across) / w, 1) ** n) ** (1 / n)
        return middle + far if view == "front" else middle - far

    def mesh(self):
        a = np.arange(self.sides) * 2 * np.pi / self.sides + np.pi / self.sides
        bend = lambda v: np.sign(v) * np.abs(v) ** self.power
        p = [(w * bend(np.sin(t)), row, (f + b) / 2 + (f - b) / 2 * bend(np.cos(t))) for row, w, f, b in self.rings for t in a]
        n, s = len(self.rings), self.sides
        faces = [[i * s + j, i * s + (j + 1) % s, (i + 1) * s + (j + 1) % s, (i + 1) * s + j] for i in range(n - 1) for j in range(s)]
        return np.array(p), faces + [list(range(s)), list(range((n - 1) * s, n * s))]


def spot(view, across, row, depth):
    return np.array((across, row, depth) if view != "side" else (depth, row, across), float)


def height(middle, way, tris):
    """How far out the hair reaches from the middle in a direction."""
    a, b, c = tris[:, 0] - middle, tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    h = np.cross(way, c)
    d = (b * h).sum(1)
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    u = -(a * h).sum(1) / d
    q = np.cross(-a, b)
    v, t = q @ way / d, (c * q).sum(1) / d
    hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return t[hit].max() if hit.any() else 0.


def laid(rings, spots, middle, under):
    """The edges of a lock which lies on other hair: along it smoothly, so much above it as written."""
    n = sum("^" in r[-1 if len(r) == 3 else 4] for r in rings)
    free, rings, spots = spots[n:], rings[:n], spots[:n]
    lift = [[float(d.split("^")[1]) for d in (r[2 if len(r) == 3 else 4].split("/") * 2)[:len(q)]] for r, q in zip(rings, spots)]
    ways = [[(p - middle) / np.linalg.norm(p - middle) for p in q] for q in spots]
    far = np.array([[height(middle, w, under) for w in (q * 2)[:2]] for q in ways])
    even = far.copy()
    even[1:-1] = (far[:-2] + 2 * far[1:-1] + far[2:]) / 4
    far = np.maximum(far, even)
    return [[middle + w * (far[i, j] + lift[i][j]) for j, w in enumerate(ways[i])] for i in range(n)] + free


def lock(base, view, rings, middle, under):
    """Points and faces of a lock. under: triangles of the hair which is there already."""
    axis = np.array({"front": (0, 0, 1), "back": (0, 0, -1), "side": (1, 0, 0)}[view], float)
    sign = -1 if view == "back" else 1
    spots = []
    for r in rings:
        ends = [r[:2]] if len(r) == 3 else [r[:2], r[2:4]]
        over = r[2 if len(r) == 3 else 4].split("/")
        # An edge on the base follows it round the head
        deep = [base.depth(view, float(a), float(y)) + sign * float(d[1:]) if d[0] == "~" else float(d.split("^")[0])
                for (a, y), d in zip(ends, over * 2)]
        spots.append([spot(view, float(a), float(y), d) for (a, y), d in zip(ends, deep)])
    if "^" in rings[0][4]:
        spots = laid(rings, spots, middle, under)
    return body(spots, [float(r[5]) for r in rings[:-1]], axis, middle)


def body(spots, thick, axis, middle, sink=SINK, keel=None):
    """Points and faces of a lock from its two edges at every ring and its point. axis: whence it was seen; sink: how
    far its inner side lies behind the edges, as a share of its thickness; keel: how far towards the middle of the
    head it reaches at every ring instead (0: not at all, 1: to the middle)."""
    p, m = [], len(ACROSS) + 1
    for q, thick, deep in zip(spots, thick + [0], (keel or [0] * len(thick)) + [0]):
        if len(q) == 1:
            p.append(q[0])
            continue
        a, b = q
        c = (a + b) / 2
        out = axis + (c - middle) / np.linalg.norm(c - middle)
        out -= (b - a) * (out @ (b - a)) / ((b - a) @ (b - a))
        out /= np.linalg.norm(out)
        p += [a + (b - a) * s + out * thick * h for s, h in zip(ACROSS, HIGH)] + [(c - out * thick * sink) * (1 - deep) + middle * deep]
    n, faces = len(spots) - 1, [list(range(m))]
    for i in range(n - 1):
        for j in range(m):
            k = (j + 1) % m
            faces.append([i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j])
    faces += [[(n - 1) * m + j, (n - 1) * m + (j + 1) % m, n * m] for j in range(m)]
    return np.array(p), faces


def three(p, faces):
    """Triangles; a face of four is folded so that it bulges."""
    out, c = [], p.mean(0)
    for f in faces:
        if len(f) == 4:
            far = [np.linalg.norm((p[f[i]] + p[f[i + 2]]) / 2 - c) for i in (0, 1)]
            f = f if far[0] >= far[1] else f[1:] + f[:1]
        out += [[f[0], f[i], f[i + 1]] for i in range(1, len(f) - 1)]
    return orient(out, p * (1, -1, 1))


def read(text):
    """(colours, base, the row where its darker colour starts, [(name, view, words, rings)])"""
    colours, base, locks, now = None, None, [], None
    for line in text.splitlines():
        v = line.split("#")[0].split() if not line.startswith("colour") else line.split()
        if not v:
            continue
        if v[0] == "colour":
            colours = v[1:3]
        elif v[0] == "base":
            now, base = [], (int(v[1]), float(v[2]))
            rings = now
        elif v[0] == "lock":
            now = []
            locks.append((v[1], v[2], v[3:], now))
        else:
            now.append(v)
    return colours, Base(rings, base[0]), base[1], locks


def built(text):
    """(colours, [(name, points, triangles, which of them have the darker colour)]), points as x, row, ahead."""
    colours, base, low, locks = read(text)
    p, f = base.mesh()
    t = three(p, f)
    middle, parts = (p.min(0) + p.max(0)) / 2, [("base", p, t, p[np.array(t), 1].mean(1) > low)]
    middle[1] = np.interp(.4, (0, 1), (p[:, 1].min(), p[:, 1].max()))
    for name, view, more, rings in locks:
        p, f = lock(base, view, rings, middle, np.concatenate([q[np.array(t)] for _, q, t, _ in parts]))
        t = three(p, f)
        dark = np.full(len(t), "shade" in more) if "shade" in more or "lit" in more else under(p, t)
        parts.append((name, p, t, dark))
        if "mirror" in more:
            parts.append((name + "_l", p * (-1, 1, 1), [q[::-1] for q in t], dark))
    return colours, parts


def under(p, t):
    """Which triangles look down."""
    q = p[np.array(t)] * (1, -1, 1)
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    return n[:, 1] < -.55 * np.linalg.norm(n, axis=1)


def main():
    style = sys.argv[sys.argv.index("--style") + 1] if "--style" in sys.argv else "locks"
    (lit, shade), parts = built((CHARACTER_DIR / "hair" / style / "locks.txt").read_text("utf8"))
    m = DATA["views"]["front"]["measure"]
    k = DATA["height"] / (m["sole"] - m["crown"])
    project = json.loads((OUT / f"{NAME}.lowpoly.json").read_text("utf8"))
    mesh = project["objects"][0]["mesh"]
    body = (np.array(mesh["positions"]).reshape(-1, 3) / k - (0, m["sole"], 0)) * (1, -1, 1)
    tris = np.array([(f[0], f[i], f[i + 1]) for f in mesh["faces"] for i in range(1, len(f) - 1)])
    x, t, dark = whole(parts, body, tris, .6)
    found = checks.topology(t)
    bad = any(found[n] for n in ("open_edges", "crowded_edges", "inconsistent_edges", "pinched_vertices"))
    points, faces, regions = (x * (1, -1, 1) + (0, m["sole"], 0)) * k, t.tolist(), ["hair_shade" if d else "hair" for d in dark]
    for r in project["regions"]:
        if r["id"] == "hair":
            r["color"] = lit
    project["regions"].append({"id": "hair_shade", "name": "Hair.Shade", "color": shade, "tintable": True})
    project["objects"].append({
        "id": 2, "name": "Hair_01_fixed", "color": "#cccccc", "position": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1],
        "bone": "Head", "category": "Hair",
        "mesh": {"positions": np.round(points, 6).ravel().tolist(), "faces": faces, "regions": regions}})
    path = OUT / f"{NAME}_{style}.lowpoly.json"
    path.write_text(json.dumps(project), "utf8")
    bare = sum(len(f) - 2 for f in project["objects"][0]["mesh"]["faces"])
    print(f"hair of locks {'FAIL' if bad else 'PASS'}  {len(faces)} tris, one skin of {len(parts)} locks with "
          f"{sum(len(t) for _, _, t, _ in parts)}  whole character {bare + len(faces)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.exit(main())
