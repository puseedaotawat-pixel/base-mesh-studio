"""Clothes laid by hand, put on a faceted character: out/<id>/<id>_<outfit>.lowpoly.json.

    python facet_wear.py --character <id> --outfit <outfit>     (after facet_hair.py)

characters/<id>/wear/<outfit>/cage.txt holds the pieces, read from the outfit's picture
in the pixels of the character's own picture: x from the middle, row, column of the side
view. The arms hang in the picture and are level on the model, so what sits on an arm is
turned with it (corners of an "arm" piece: along the arm, above its axis, column). Every object is a piece of its own that bends with the skin under it
("worn"), named after its slot in the game (docs/character-assets.md).

The words of cage.txt, one per line:
  hair <style>                                the hair worn with it, already on the character
  axis <column>                               the body's axis in the side view
  region <id> <name> <colour> [dye]           a colour; dye = the game may change it
  object <name> [<bone>]                      bends with the skin, or rides on one bone
  piece <name> <region> [mirror|both] [arm|skirt|cape] [sheet] [laid]
        mirror: the half with x >= 0, joined to its mirror image where x = 0
        both:   once on every side;  arm: rings along the level arm;  cape: beyond the
        shoulders it lies on the arms;  skirt: below the crotch it still goes round both legs;
        sheet: its rings are not closed;  laid: plates and frames without the side they lie on
  region:<id>                                 the colour of what follows
  wrap <off> <row> <row> <rings of the arm>   the body's own facets, moved outwards
  at <corner> <x row column> ...              corners by name (also moves a wrapped one)
  from <corner> ...                           the ring that the next one goes on from
  ring <name> <x row column> ...              a ring, joined to the one before it
  arc <name> <along top low back ahead [under [bow]]>   the same on an arm, eight corners;
        under: how far along at the bottom, bow: how much further at the front and back
  lip <in> <back>                             a hem: a ring further in, and back into the piece
  close                                       a lid on the last ring
  on <piece> ...                              from here on a corner may be @<angle> <row> <lift>: so far
        outside these finished pieces (0 front, 90 the side with x > 0, 180 back)
  = <corner> <corner> <corner> / ...          facets
  thick <n> [region]                          the piece becomes a closed plate (the region: its back)
  rim <n>                                     only its edges get that thickness: nobody sees its back
  band <half width> <thick> <x row column> ...    a strap along a path
  plane <corner> <corner> <corner>            where plates and frames lie
  plate <lift> <thick> <x row> ...            a flat shape on the plane
  frame <lift> <thick> <bar> <x row> ...      a buckle: the outline of its outer edge
"""
import json
import sys

import numpy as np

import cage
import facet
from pose import arm_share, raised, shoulder, triangles_of
from subject import CHARACTER_DIR, DATA, NAME, OUT

OUTFIT = sys.argv[sys.argv.index("--outfit") + 1] if "--outfit" in sys.argv else "adventurer"
FOLDER = CHARACTER_DIR / "wear" / OUTFIT
BEYOND = 80         # from here on outwards a cape lies on the arm
MIDDLE = 662.0      # column of the body's axis, unless cage.txt says otherwise


class Arm:
    """The arm as it hangs in the cage's own picture: the joints, and distances along them."""
    def __init__(self, marks):
        self.p = [marks.at(k) for k in ("shoulder", "elbow", "wrist", "fingertip")]
        self.long = [np.linalg.norm(b - a) for a, b in zip(self.p, self.p[1:])]

    def level(self, x, y):
        """A place in the picture -> along the arm, above its axis."""
        found, start = [], 0.0
        for i, (a, b) in enumerate(zip(self.p, self.p[1:])):
            way = (b - a) / self.long[i]
            d, up = np.dot((x, y) - a, way), np.dot((x, y) - a, (way[1], -way[0]))
            past = max((-np.inf if i == 0 else 0) - d, 0, d - (np.inf if i == 2 else self.long[i]))
            found.append((past + abs(up), start + d, up))
            start += self.long[i]
        return min(found)[1:]

    def hanging(self, d, up):
        """The other way round."""
        i = 0
        while i < 2 and d > self.long[i]:
            d -= self.long[i]
            i += 1
        way = (self.p[i + 1] - self.p[i]) / self.long[i]
        # Round the bend of a joint both directions count
        for j, t in ((i - 1, d), (i + 1, self.long[i] - d)):
            if 0 <= j <= 2 and t < 12:
                other = (self.p[j + 1] - self.p[j]) / self.long[j]
                way_up = way + other * (1 - t / 12)
                break
        else:
            way_up = way
        way_up = way_up / np.linalg.norm(way_up)
        return self.p[i] + way * d + up * np.array([way_up[1], -way_up[0]])


class Place:
    """Where a corner goes: (x, row, column) or (along, up, column) -> x, up, forwards in
    pixels of the character's picture, arms level. With `posed`, arms as in the picture."""
    def __init__(self, fit, posed=False):
        self.fit, self.posed, self.bones, self.own = fit, posed, Arm(fit.a), Arm(fit.b)
        self.crotch, self.middle = fit.a.row("crotch"), MIDDLE

    def body(self, x, y, c, skirt=False):
        side, x = (-1 if x < 0 else 1), abs(x)
        q = self.fit.body(x, min(y, self.crotch) if skirt else y, c)
        if skirt:
            q[1] = float(self.fit.row(y))
        return np.array([side * q[0], -q[1], q[2]])

    def arm(self, d, up, c, side=1):
        q = self.fit.arm(d, up, c)
        if self.posed:
            i, t = 0 if up > 0 else 1, np.clip(d / 45, 0, 1)
            k = np.interp(d, self.fit.stations, self.fit.thick[:, i])
            q[:2] = self.own.hanging(float(self.fit.along(d)), up * ((1 - t) * self.fit.root[0][i] + t * k))
        return np.array([side * q[0], -q[1], q[2]])

    def axis(self):
        """How far forwards the axis lies."""
        return self.middle - self.fit.a.side_zero

    def cape(self, x, y, c):
        if abs(x) < BEYOND:
            return self.body(x, y, c)
        return self.arm(*self.bones.level(abs(x), y), c, -1 if x < 0 else 1)


class Ray(float):
    """The first number of a corner that is given by its angle round the axis."""


def numbers(words, n):
    v = np.array([Ray(w[1:]) if w[0] == "@" else float(w) for w in words], object)
    if len(v) % n:
        raise ValueError(f"{len(v)} numbers, not a multiple of {n}: {' '.join(words[:6])} ...")
    return v.reshape(-1, n)


def turned(faces, p):
    """Neighbours agree on their direction, and the piece looks outwards."""
    beside = {}
    for i, f in enumerate(faces):
        for a, b in zip(f, f[1:] + f[:1]):
            beside.setdefault(frozenset((a, b)), []).append((i, a, b))
    if crowded := [e for e, v in beside.items() if len(v) > 2]:
        raise ValueError(f"edges with more than two facets: {[p[sorted(e)].round(1).tolist() for e in crowded]}")
    out = [None] * len(faces)
    for first in range(len(faces)):
        if out[first] is not None:
            continue
        flip, todo = {first: False}, [first]
        while todo:
            i = todo.pop()
            f = faces[i]
            for a, b in zip(f, f[1:] + f[:1]):
                for j, c, d in beside[frozenset((a, b))]:
                    if j != i and j not in flip:
                        flip[j] = flip[i] ^ ((a, b) == (c, d))
                        todo.append(j)
        mine = [faces[i][::-1] if turn else list(faces[i]) for i, turn in flip.items()]
        middle = p[sorted({v for f in mine for v in f})].mean(0)
        volume = sum(np.dot(p[f[0]] - middle, np.cross(p[f[k]] - middle, p[f[k + 1]] - middle))
                     for f in mine for k in range(1, len(f) - 1))
        for i, f in zip(flip, mine):
            out[i] = f if volume > 0 else f[::-1]
    return out


def triangles(faces, p, colours):
    """Four corners are hardly ever level: folded so that the ridge stands out."""
    out, own = [], []
    for f, c in zip(faces, colours):
        if len(f) == 4:
            a, b, d, e = p[f]
            if np.dot(np.cross(b - a, d - a), e - a) > 0:
                f = f[1:] + f[:1]
        new = [[f[0], f[k], f[k + 1]] for k in range(1, len(f) - 1)]
        out += new
        own += [c] * len(new)
    return out, own


def outside(tris, angle, y, lift, z0):
    """The place at a height where a level ray from the axis leaves these triangles, and a bit further."""
    way = np.array([np.sin(np.radians(angle)), 0, np.cos(np.radians(angle))])
    a, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    h = np.cross(way, e2)
    det = (e1 * h).sum(1)
    det = np.where(np.abs(det) < 1e-9, np.inf, det)
    s = np.array([0, y, z0]) - a
    u, q = (s * h).sum(1) / det, np.cross(s, e1)
    v, far = (q @ way) / det, (e2 * q).sum(1) / det
    hit = far[(u > -1e-6) & (v > -1e-6) & (u + v < 1 + 1e-6) & (far > 0) & np.isfinite(det)]
    if not len(hit):
        raise ValueError(f"nothing under the corner at {angle:g} degrees, height {-y:.1f}")
    out = np.array([0, y, z0]) + way * (hit.max() + lift)
    out[0] = 0.0 if angle % 180 == 0 else out[0]
    return out


class Piece:
    def __init__(self, words, place, others=None):
        self.name, self.colour, *kind = words
        self.kind, self.place, self.others, self.under = set(kind), place, others or {}, None
        self.at, self.faces, self.colours, self.last, self.n = {}, [], [], None, 0
        self.solids = []                # finished by themselves: straps, plates, buckles
        self.thick, self.back, self.lining = 0, True, None
        self.plane, self.hem, self.way = None, None, None

    def do_on(self, *names):
        self.under = np.concatenate([p[np.array(t)] for n in names for p, t, _ in self.others[n].finish()])

    def where(self, q):
        if isinstance(q[0], Ray):
            f = self.place.fit
            y = q[1] if "skirt" in self.kind else f.body(0, q[1], self.place.middle)[1]
            return outside(self.under, q[0], -float(f.row(y) if "skirt" in self.kind else y), q[2], self.place.axis())
        q = np.asarray(q, float)
        if "arm" in self.kind:
            return self.place.arm(*q)
        return self.place.cape(*q) if "cape" in self.kind else self.place.body(*q, "skirt" in self.kind)

    def put(self, name, q):
        self.at[name] = self.where(q)

    def open(self, ring):
        """Half a ring, that its mirror image completes, or a sheet."""
        return "sheet" in self.kind or "mirror" in self.kind and any(abs(self.at[n][0]) < 1e-6 for n in ring)

    def add(self, faces):
        for f in faces:
            f = [n for i, n in enumerate(f) if n != f[i - 1]]
            if len(f) > 2:
                self.faces.append(f)
                self.colours.append(self.colour)

    def join(self, ring):
        if self.last:
            a, b = self.last, ring
            if len(a) != len(b):
                raise ValueError(f"{self.name}: rings of {len(a)} and {len(b)} corners")
            ends = len(a) - 1 if self.open(ring) else len(a)
            self.add([[a[i], b[i], b[(i + 1) % len(b)], a[(i + 1) % len(a)]] for i in range(ends)])
        self.last = ring

    def line(self, word, *v):
        getattr(self, "do_" + {"=": "faces", "from": "start"}.get(word, word))(*v)

    def do_wrap(self, off, low, high, arms):
        """The body's facets between two rows and the first rings of the arm."""
        own = self.place.fit.cage
        off, low, high = float(off), float(low), float(high)
        rings = tuple(arms.split(","))
        inside = lambda n: (own.points[n][1] >= low and own.points[n][1] <= high) if n in own.points else n.startswith(rings)
        keep = [f for f, part in zip(own.faces, own.parts) if part in ("torso", "arm", "hips", "leg", "hand", "foot") and all(map(inside, f))]
        used = {n for f in keep for n in f}
        half = {n: self.place.body(*own.points[n]) if n in own.points else self.place.arm(*own.limb[n]) for f in own.faces for n in f}
        # Outwards = across the body's own skin
        names, p, faces, _ = cage.whole({n: (0.0 if own.points.get(n, (1,))[0] == 0 else q[0], *q[1:]) for n, q in half.items()}, own.faces, own.parts)
        out = np.zeros_like(p)
        for f in faces:
            n = sum(np.cross(p[f[k]] - p[f[0]], p[f[k + 1]] - p[f[0]]) for k in range(1, len(f) - 1))
            for v in f:
                out[v] += n / np.linalg.norm(n)
        for (n, side), q, o in zip(names, p, out):
            if side > 0 and n in used:
                self.at[n] = q + o / np.linalg.norm(o) * off
        self.add(keep)

    def do_at(self, *v):
        for i in range(0, len(v), 4):
            self.put(v[i], numbers(v[i + 1:i + 4], 3)[0])

    def do_start(self, *names):
        self.last = list(names)

    def do_ring(self, name, *v):
        ring = []
        for i, q in enumerate(numbers(v, 3)):
            self.put(f"{name}{i}", q)
            ring.append(f"{name}{i}")
        self.join(ring)

    def do_arc(self, name, *v):
        along, top, low, back, ahead, under, bow = map(float, [*v, v[0], 0] if len(v) == 5 else [*v, 0][:7])
        ring = []
        for i, (u, w) in enumerate(cage.SECTION):
            self.at[f"{name}{i}"] = self.place.arm(
                along + (under - along) * (1 - u) / 2 + bow * abs(w), (top - low) / 2 + u * (top + low) / 2, (back + ahead) / 2 + w * (ahead - back) / 2)
            ring.append(f"{name}{i}")
        self.join(ring)

    def do_lip(self, inwards, back):
        """Back = against the direction the last band ran in."""
        ring = self.last
        p = np.array([self.at[n] for n in ring])
        whole = np.concatenate([p, p * (-1, 1, 1)]) if self.open(ring) else p
        before = [n for f in self.faces for n in f if set(f) & set(ring) and n not in ring]
        middle = whole.mean(0)
        way = np.mean([self.at[n] for n in before], 0) - p.mean(0)
        if ring == self.hem:            # a second lip goes on the same way
            way = self.way
        elif "arm" in self.kind or ("mirror" in self.kind and not self.open(ring)):
            way = way / np.linalg.norm(way)
        else:
            way = np.array([0, np.sign(way[1]), 0])
        new = []
        for n, q in zip(ring, p):
            to = middle - q
            to -= way * np.dot(to, way)
            size = np.linalg.norm(to)
            self.at[n + "'"] = q + to / max(size, 1e-6) * min(float(inwards), size * 0.9) + way * float(back)
            new.append(n + "'")
        self.join(new)
        self.hem, self.way = new, way

    def do_close(self):
        self.add([self.last])

    def do_faces(self, *words):
        self.add([f.split() for f in " ".join(words).split("/")])

    def do_thick(self, n, lining=None):
        self.thick, self.lining = float(n), lining

    def do_rim(self, n):
        self.thick, self.back = float(n), False

    def do_band(self, half, thick, *v):
        q = numbers(v, 3)
        p = np.array([self.where(u) for u in q])
        rows = []
        for i in range(len(p)):
            way = p[min(i + 1, len(p) - 1)] - p[max(i - 1, 0)]
            way /= np.linalg.norm(way)
            out = p[i] - np.array([0, p[i][1], self.place.axis()])
            if q[i][1] < self.place.fit.a.row("shoulder") - 19:         # over the shoulder: upwards
                out = np.array([0, 1.0, 0]) + 0.02 * out
            out -= way * np.dot(out, way)
            out /= np.linalg.norm(out)
            across = np.cross(way, out) * float(half)
            rows.append([p[i] - across, p[i] + across, p[i] + across + out * float(thick), p[i] - across + out * float(thick)])
        points, n = np.concatenate(rows), len(rows)
        faces = [[4 * i + k, 4 * i + (k + 1) % 4, 4 * i + 4 + (k + 1) % 4, 4 * i + 4 + k] for i in range(n - 1) for k in range(4)]
        self.solids.append((points, faces + [[0, 1, 2, 3], [4 * n - 4 + k for k in range(4)]], self.colour))

    def do_plane(self, *names):
        a, b, c = (self.at[n] for n in names)
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        away = a - np.array([0, a[1], self.place.axis()])
        self.plane = a, n * (1 if np.dot(n, away) > 0 else -1)

    def on_plane(self, xy):
        """Places seen from the front, on the plane."""
        a, n = self.plane
        out = []
        for x, y in xy:
            q = self.place.body(x, y, self.place.middle, True)
            q[2] = a[2] - ((q[0] - a[0]) * n[0] + (q[1] - a[1]) * n[1]) / n[2]
            out.append(q)
        return np.array(out)

    def do_plate(self, lift, thick, *v):
        low = self.on_plane(numbers(v, 2)) + self.plane[1] * float(lift)
        n = len(low)
        faces = [list(range(n)), [n + i for i in range(n)]] + [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
        faces = faces["laid" in self.kind:]
        self.solids.append((np.concatenate([low, low + self.plane[1] * float(thick)]), faces, self.colour))

    def do_frame(self, lift, thick, bar, *v):
        outer = self.on_plane(numbers(v, 2)) + self.plane[1] * float(lift)
        n, up, middle = len(outer), self.plane[1] * float(thick), outer.mean(0)
        inner = []
        for i in range(n):              # in from both sides that meet here
            a, b, c = outer[i - 1], outer[i], outer[(i + 1) % n]
            u, w = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
            inner.append(b + (u + w) / max(np.linalg.norm(np.cross(u, w)), 0.2) * float(bar))
        p = np.concatenate([outer, inner, outer + up, np.array(inner) + up])
        faces = []
        for i in range(n):
            j = (i + 1) % n
            faces += [[2 * n + i, 2 * n + j, 3 * n + j, 3 * n + i], [i, j, 2 * n + j, 2 * n + i], [n + i, n + j, 3 * n + j, 3 * n + i], [i, j, n + j, n + i]][:3 if "laid" in self.kind else 4]
        self.solids.append((p, faces, self.colour))

    def finish(self):
        """[(points, facets, colours)], every facet a triangle that looks outwards."""
        out = []
        if self.faces:
            names = list(dict.fromkeys(n for f in self.faces for n in f))
            index = {n: i for i, n in enumerate(names)}
            p = np.array([self.at[n] for n in names])
            faces, colours = [[index[n] for n in f] for f in self.faces], list(self.colours)
            if self.thick:
                skin = np.zeros_like(p)
                for f in turned(faces, p):
                    n = sum(np.cross(p[f[k]] - p[f[0]], p[f[k + 1]] - p[f[0]]) for k in range(1, len(f) - 1))
                    skin[f] += n / np.linalg.norm(n)
                middle = np.abs(p[:, 0]) < 1e-6 if "mirror" in self.kind else np.zeros(len(p), bool)
                skin[middle, 0] = 0         # there it goes on in its mirror image
                inner = p - skin / np.linalg.norm(skin, axis=1)[:, None] * self.thick
                seen = {}
                for f, c in zip(faces, colours):
                    for a, b in zip(f, f[1:] + f[:1]):
                        seen.setdefault(frozenset((a, b)), []).append((a, b, c))
                n = len(p)
                rim = [e[0] for e in seen.values() if len(e) == 1 and not (middle[e[0][0]] and middle[e[0][1]])]
                if self.back:
                    faces, colours = faces + [[n + i for i in f] for f in faces], colours + [self.lining or c for c in colours]
                faces, colours = faces + [[a, b, n + b, n + a] for a, b, _ in rim], colours + [c for *_, c in rim]
                p = np.concatenate([p, inner])
                used = sorted({i for f in faces for i in f})
                p, faces = p[used], [[used.index(i) for i in f] for f in faces]
            if "mirror" in self.kind:
                n, twin = len(p), {}
                extra = []
                for i, q in enumerate(p):
                    if abs(q[0]) < 1e-6:
                        twin[i] = i
                    else:
                        twin[i] = n + len(extra)
                        extra.append(q * (-1, 1, 1))
                faces = faces + [[twin[i] for i in f] for f in faces]
                colours = colours * 2
                p = np.concatenate([p, extra]) if extra else p
            out.append((p, faces, colours))
        out += [(p, f, [c] * len(f)) for p, f, c in self.solids]
        done = []
        for p, faces, colours in out:
            faces = turned(faces, p)
            tris, colours = triangles(faces, p, colours)
            done.append((p, tris, colours))
            if "both" in self.kind:
                done.append((p * (-1, 1, 1), [t[::-1] for t in tris], colours))
        return done


def read(text, place):
    """[(object's name, points, triangles, colours)], {region: (name, colour, dye)}, {object: bone}"""
    regions, objects, piece, bones, known = {}, [], None, {}, {}
    for number, line in enumerate(text.splitlines(), 1):
        word, *v = line.split("//")[0].split() or [""]
        if not word:
            continue
        try:
            if word == "hair":
                pass
            elif word == "axis":
                place.middle = float(v[0])
            elif word == "region":
                regions[v[0]] = (v[1], v[2], len(v) > 3)
            elif word.startswith("region:"):
                piece.colour = word[7:]
            elif word == "object":
                objects.append((v[0], []))
                bones[v[0]] = v[1] if len(v) > 1 else None
            elif word == "piece":
                piece = known[v[0]] = Piece(v, place, known)
                objects[-1][1].append(piece)
            else:
                piece.line(word, *v)
        except Exception as e:
            raise ValueError(f"cage.txt line {number}: {e}") from e
    out = []
    for name, pieces in objects:
        points, tris, colours, at = [], [], [], 0
        for q in pieces:
            try:
                done = q.finish()
            except ValueError as e:
                raise ValueError(f"piece {q.name}: {e}") from e
            for p, t, c in done:
                points.append(p)
                tris += [[at + i for i in f] for f in t]
                colours += c
                at += len(p)
        out.append((name, np.concatenate(points), tris, colours))
    if unknown := {c for *_, cs in out for c in cs} - set(regions):
        raise ValueError(f"no such region: {unknown}")
    return out, regions, bones


def hair_with(text):
    """The hairstyle an outfit is worn with, or ""."""
    return next((line.split()[1] for line in text.splitlines() if line.startswith("hair ")), "")


def fitted():
    """Where the body's corners are read from its own picture, so are the clothes'."""
    fit = facet.fitted(DATA, {v: np.load(OUT / f"{v}.npy") for v in ("front", "side")})[0]
    return fit.b, fit


def main():
    m, fit = fitted()
    k, low = DATA["height"] / (m.row("sole") - m.crown), -m.row("sole")
    text = (FOLDER / "cage.txt").read_text("utf8")
    objects, regions, bones = read(text, Place(fit))
    hair = hair_with(text)
    project = json.loads((OUT / (f"{NAME}_{hair}.lowpoly.json" if hair else f"{NAME}.lowpoly.json")).read_text("utf8"))
    # Round the shoulders the clothes are to look as in the picture when the arms hang
    own = project["objects"][0]
    p, marks, sole = np.array(own["mesh"]["positions"]).reshape(-1, 3) / k, [m.at(n) for n in ("shoulder", "elbow", "wrist")], -low
    joint = shoulder(own, 1 / k)
    skin = p, triangles_of(own["mesh"]["faces"]), arm_share(p, joint)
    for n, ((name, p, tris, colours), (_, wanted, *_)) in enumerate(zip(objects, read(text, Place(fit, True))[0])):
        if not bones[name]:
            up = np.array([0, sole, 0])
            objects[n] = name, raised(wanted + up, p + up, np.array(tris), skin, joint, marks, sole) - up, tris, colours
    known = {r["id"]: r for r in project["regions"]}
    for i, (name, colour, dye) in regions.items():
        if i not in known:
            project["regions"].append({"id": i, "name": name, "color": colour, "tintable": dye})
        else:
            known[i].update({"name": name, "color": colour, "tintable": dye})
    total, bad = sum(len(f) - 2 for o in project["objects"] for f in o["mesh"]["faces"]), []
    for n, (name, p, tris, colours) in enumerate(objects):
        p = np.round((p - (0, low, 0)) * k, 6)
        a, b, c = (p[np.array(tris)[:, i]] for i in range(3))
        flat = int((np.linalg.norm(np.cross(b - a, c - a), axis=1) < 1e-8).sum())
        if flat:
            bad.append(f"{name}: {flat} facets without area")
        total += len(tris)
        print(f"   {name:32s} {len(tris):5d} tris")
        project["objects"].append({
            "id": 10 + n, "name": name, "color": "#cccccc", "position": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1],
            **({"bone": bones[name]} if bones[name] else {"worn": True}),
            "mesh": {"positions": p.ravel().tolist(), "faces": tris, "regions": colours}})
    print(f"outfit {'FAIL' if bad else 'PASS'}  whole character {total} tris  {'; '.join(bad)}")
    path = OUT / f"{NAME}_{OUTFIT}.lowpoly.json"
    path.write_text(json.dumps(project), "utf8")
    print(f"   {path.name} written")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.exit(main())
