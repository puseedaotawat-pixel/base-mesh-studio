"""The hair of a character, made from its pictures: out/<id>/<id>_<style>.lowpoly.json.

    python hair_trace.py --character <id> [--style <name>]      (after facet.py)

For a character whose pictures show it with its hair on ("dressed" in character.json). If a finished hair (ready.py)
explains the pictures well, it is fitted to them. Else the hair is made anew: hair_mask.py finds the
hair's pixels, hair_views.py and hair_solid.py its form in space. A flat style gets facets in one colour (Flat),
the others a rounded hair with the picture painted on it (Smooth). The hair rides the head (Hair_01_fixed); a
pony tail or a braid is an object of its own, which swings from it (Hair_01).

Also writes out/<id>/hair.json: how well the hair covers the picture's, or that the pictures show none.
"""
import copy
import hashlib
import json
import sys

import numpy as np

import hair_band
import hair_bunch
import hair_fringe
from hair_fall import Fall, falling
from hair_chart import Outer, Skull, Under
from hair_fit import faced, fitted, islands, overlap, seen, tube, worth
from hair_locks import Locks, Tail, falls
from hair_found import SHADE, Found, clear
from hair_horns import Bare
from hair_marks import Marked
from hair_net import Cap, Net, Shade
from hair_paint import hexed, linear, png, screen
from hair_pixels import away, drop
from hair_points import Points, short
from hair_shape import Shape, cover, likeness
from hair_solid import Solid, curls
from hair_spikes import Spikes
from hair_tint import SIZE, Tint, based, painting
from hair_views import Parts, Shell, Views, covering, deeper
from sheet import opened

STYLE = "picture"       # what the hairstyle is called unless --style says otherwise
NOTHING = 3             # the exit code when there is no hair to make
LIES = .75              # hair laid on the head covers so much of every view's, or it is no such hair
BRIGHT = 96.5           # painted hair: the region's colour is as light as this share of the hair


class Known:
    """What the pictures tell about the hair, before anything of it is built: its views and their masks (V),
    its parts (P), the shell round the head (S) and the bald head (skull)."""
    def __init__(self, q, lined=False, bunches=None, over=False, fringe=False):
        """q: what hair_mask.Masks.known() gives; lined: see hair_views.Views; bunches: what is left out of the hair
        (hair_bunch.Bunches); over: whether the hair is to cover all of the head behind (hair_views.covering);
        fringe: whether the ends of its locks on the forehead are left out (hair_fringe.Fringe)."""
        self.V, self.bunches, self.fringe = Views(q, lined), bunches, None
        if bunches:
            self.V = bunches.without(self.V)
        self.over = over
        if over:
            self.V = covering(self.V)
        if fringe:
            self.fringe = hair_fringe.Fringe(self.V)
            self.V = self.fringe.core
        self.P = Parts(self.V)
        self.S = Shell(self.P)
        self.u = self.V.u
        self.V.bulk = self.S.covers()
        self.skull = Skull(self.V, self.S)


def area_of(C):
    """The hair's surface on a chart, in units of u squared."""
    across, down = np.gradient(C.p / C.u, axis=1), np.gradient(C.p / C.u, axis=0)
    return float(np.linalg.norm(np.cross(across, down), axis=2)[C.region()].sum())


def one_mesh(parts):
    """Several pieces, each (points, triangles), as one."""
    first = np.cumsum([0] + [len(x) for x, _ in parts])
    return np.concatenate([x for x, _ in parts]), np.concatenate([t + k for (_, t), k in zip(parts, first)])


def rooted(H, p):
    """How far a curl's root has to go down to reach into the hair of the head."""
    S, u = H.S, H.u
    a = np.linspace(-np.pi, np.pi, 73)
    q = S.at(a[None], np.linspace(0, len(S.rows) - 1, 200)[:, None]).reshape(-1, 3)
    near = np.hypot(q[:, 0] - p[0], q[:, 2] - p[2]) < .12 * u
    return float(np.clip((q[near, 1].min() if near.any() else p[1]) - p[1] + .12 * u, .22 * u, .8 * u))


def spiky(H):
    """What is known, and the pointed ends of the locks if those stand out all round a short hair. Drawn with a dark
    line they are often nothing but line: then all is seen anew with it."""
    if not short(H.V):
        return H, None
    lined = any(v.get("line", np.zeros(1)).any() for v in H.V.q["views"])
    L = H
    if lined and H.bunches:         # with their lines the views are larger: the bunches anew
        B = hair_bunch.Bunches(Views(H.V.q, True))
        L = Known(H.V.q, True, B, H.over, bool(H.fringe)) if B.parts else H
    elif lined:
        L = Known(H.V.q, True, None, H.over, bool(H.fringe))
    ends = Points(L, curls(L.V, L.S, lambda p: rooted(L, p)))
    return (L, ends) if ends.tips else (H, None)


def hanging(V, parts):
    """The pieces behind the head that hang down and swing. The others, buns, ride the head."""
    return [p for p in parts if p[0][:, 1].max() > V.iris]


def missing(H, T, parts, fine=False):
    """Thin layers on the skin for what the pictures show of the hair and its parts leave bare. fine: small ones too,
    such as the hair before and behind an ear, which only the side view looks at."""
    V, u = H.V, H.u
    who = seen(V, parts)
    left = {k: opened(V.mask[k] & (who[k] == 0), .04 * u) for k in V.mask}
    if fine:
        left = {k: drop(m, .01 * u * u) for k, m in left.items()}
    if sum(m.sum() for m in left.values()) <= ((.1 if fine else .2) * u) ** 2:
        return []
    D = Under(H, left, .12, .02) if fine else Under(H, left)
    g = D.region().sum() * D.step ** 2 / u ** 2
    if not g > 0:
        return []
    R = Cap(D, T, max(8, int((24 if fine else 16) * g)), thick=.05)
    R.x = cover(H.skull, R.x, R.t)
    return (faced if fine else worth)(V, parts, islands(*R.closed()))


class Flat:
    """All of a flat hair: the cap, what hangs from it, pointed locks at its outline and a thin layer on the skin.
    `fixed`: what rides the head, `free`: what swings, `band`: what holds the tail, or None; `parts`: the hair."""
    def __init__(self, H, wants=(16., 12.)):
        """wants: facets of the cap for a surface of a square unit, the most first; the one that looks most like the
        picture stays."""
        self.H, V, u = H, H.V, H.u
        T, tail, locks = Tint(H), Tail(H, True), Locks(H, True)
        tips = H.P.root if H.P.root is not None and H.P.root > V.chin - .6 * u and falls(H) else None
        C, hang = Outer(H, locks.sides, tips), locks.parts + tail.parts
        A = area_of(C)
        self.worn = None if tail.band else hair_band.found(V)
        N = Net(Shade(C, T, not self.worn), first=max(.17, (A / 900) ** .5), rim=max(.045, 2.6 / u))
        self.bare = Bare(H, hang, N)
        tries = [self.built(N.fewer(int(np.clip(want * A, 60, 420))), hang, T) for want in wants]
        self.parts = max(tries, key=lambda parts: likeness(V, T, parts))
        self.free, self.band, self.colour = hanging(V, tail.parts), tail.band, based(V)
        self.fixed = [p for p in self.parts if not any(p is q for q in self.free)]
        if self.worn:           # one colour cannot show it: the pictures are painted on all of the hair
            self.band, self.colour = {"body": None, "colour": screen(self.worn.colour)}, based(V, BRIGHT)

    def built(self, net, hang, T):
        """The cap from its net, what hangs from it, and what is still missing of the picture's hair."""
        H, V, u = self.H, self.H.V, self.H.u
        S = Shape(self.bare.H, net, hang)
        points = Spikes(H, [S.closed()] + hang, S.ends, self.bare.locks, S.sight, S.points())
        parts = [points.cap] + hang
        parts += worth(V, parts, points.parts)
        return parts + missing(H, T, parts)

    def objects(self):
        """For what rides the head and what swings: points, triangles, their regions, and the painting, if any."""
        if self.worn:
            return [hair_band.painted(self.H, self.worn, self.colour, *one_mesh(parts)) for parts in filter(None, (self.fixed, self.free))]
        out = []
        for parts in filter(None, (self.fixed, self.free)):
            x, t = one_mesh(parts)
            out.append((x, t, ["hair"] * len(t), None))
        if self.band:
            x, t, regions, _ = out[0]
            x, t = one_mesh([(x, t), self.band["body"]])
            out[0] = x, t, regions + ["hair_band"] * (len(t) - len(regions)), None
        return out


class Smooth:
    """All of a smooth hair: one rounded solid for what lies round the head, lofts for what hangs from it, tubes for
    curls, and the hair's picture painted on. `fixed`, `free`, `band`, `parts`: as in Flat."""
    def __init__(self, H, most=1300):
        """most: triangles of the solid."""
        whole, B, loose = H, hair_bunch.Bunches(H.V), falling(H)
        if loose:       # its locks beside the arms are no bunches
            B.parts, B.bands = [], []
        # With bunches the hair of the head is made as if nothing hung beside it
        H = Known(H.V.q, False, B if B.parts else None, bool(B.parts) or deeper(H.V), True)
        H, ends = spiky(H)
        self.H, V, u, P = H, H.V, H.u, H.P
        seen_all = copy.copy(H)
        seen_all.V = H.fringe.full
        T = Tint(seen_all).bare() if V.q.get("hat") else Tint(seen_all)
        H.curls = loops = curls(V, H.S, lambda p: rooted(H, p))
        tail, locks = Fall(H) if loose else Tail(H, False), Locks(H, False, loose=loose)
        y = np.arange(V.R)[:, None]
        hangs = locks.parts + (tail.parts if loose else [])
        hang = seen(V, hangs) if hangs else {}
        gone = {k: P.tail[k] | (away(~(hang[k] > 0), .15 * u) < .1 * u) & (y > V.chin + .05 * u) if k in hang
                else P.tail[k] for k in V.mask}
        gone = tail.taken(gone) if loose else gone
        core = ends.core if ends else H
        M = Solid(core.S, gone, loops)
        x, t = M.surface(most)
        x = fitted(core.V, [(x, t)] + locks.parts + tail.parts, tol=.025, reach=.16, turns=2, tips=0 if ends else .3)[0][0]
        self.free, self.band = hanging(V, tail.parts), None
        cap = M.outside(x, t), t
        fringe = H.fringe.grown(cap)
        self.fixed = ([cap] + fringe + locks.parts + [tube(s["line"], s["half"], 7) for s in loops] + (ends.grown(cap) if ends else [])
                      + [p for p in tail.parts if not any(p is q for q in self.free)])
        if B.parts:     # (behind the ears the bunches hide so much that only scraps would be left to see)
            self.fixed += hair_bunch.before_ears(B.full)
            self.fixed += [p for p in missing(core, T, self.fixed + self.free, True) if p[0][:, 2].mean() > V.q["ear_z"] + .15 * u]
        else:
            before = hair_bunch.before_ears(H.fringe.full)
            if len(faced(H.fringe.full, self.fixed + self.free, before)) == 2:
                self.fixed += before
            self.fixed += missing(core, T, self.fixed + self.free, True)
        self.H, self.colour = seen_all, based(V, BRIGHT)
        first, n = len(cap[1]), sum(len(p[1]) for p in fringe)          # the locks of the fringe with all their own pixels
        plain = lambda t: (T.ends(), (np.arange(len(t)) >= first) & (np.arange(len(t)) < first + n))
        self.painted = [(x, t, *painting(T, x, t, plain(t) if i == 0 and n else None))
                        for i, (x, t) in enumerate(map(one_mesh, filter(None, (self.fixed, self.free))))]
        self.regions, self.plain = [["hair"] * len(p[1]) for p in self.painted], plain if n else None
        if B.parts:
            self.bunched(whole, B, T)
        self.parts = self.fixed + self.free

    def bunched(self, whole, B, T):
        """Puts the bunches to what swings and what holds them to what rides the head, painted with their own colours."""
        self.H, own, loose = whole, hair_bunch.Drawn(T, B), self.free
        self.free = loose + B.parts
        x, t = one_mesh(self.free)
        its = np.arange(len(t)) >= sum(len(p[1]) for p in loose)
        swings = (x, t, *painting(T, x, t, (own, its)))
        self.painted, self.regions = self.painted[:1] + [swings], self.regions[:1] + [["hair"] * len(t)]
        if B.bands:
            self.band = tied(B)
            x, t = one_mesh(self.fixed + [self.band["body"]])
            its = np.arange(len(t)) >= len(t) - len(self.band["body"][1])
            # (a share of the hair's colour like the rest, which the band's region gives back as its own)
            self.painted[0] = x, t, *painting(T, x, t, [(hair_bunch.Held(self.colour), its)] + ([self.plain(t)] if self.plain else []))
            self.regions[0] = ["hair_band" if i else "hair" for i in its]

    def objects(self):
        """For what rides the head and what swings: points, triangles, their regions, and the painting as a share
        of the hair's colour, so that the hair can be dyed, with the places of the corners in it."""
        return [(x, t, regions, (screen(image / self.colour), uv)) for (x, t, image, uv), regions in zip(self.painted, self.regions)]


def tied(B):
    """What holds the bunches: one body and its colour."""
    return {"body": one_mesh([b["body"] for b in B.bands]),
            "colour": screen(np.mean([linear(b["colour"]) for b in B.bands], 0))}


def flat(H):
    """A flat hair: of single locks where the pictures draw them clearly, on a hair that nothing holds or parts; tied
    bunches as they are, on the hair without them."""
    B = hair_bunch.Bunches(H.V)
    if B.parts:
        hair = Flat(Known(H.V.q, False, B, True))
        hair.H, hair.free, hair.parts = H, hair.free + B.parts, hair.parts + B.parts
        if B.bands and not hair.band:
            hair.band = tied(B)
        return hair
    if set(H.V.mask) >= {"front", "side"} and H.P.root is None and not hair_band.found(H.V):
        locks = clear(H.V, H.S)
        if locks:
            try:
                return Found(H, locks, based(H.V))
            except ValueError:      # they do not become one skin
                pass
    return Flat(H)


def marked(known):
    """A hair laid through its marks (hair_marks.py) and how well it covers the picture's; None if that is a hair which
    does not lie on the head: long, or in a tail."""
    try:
        hair = Marked(known)
        over = hair.overlap()
    except (ValueError, IndexError, np.linalg.LinAlgError):
        return None, None
    return (hair, over) if min(over.values()) > LIES else (None, None)


# ------------------------------------------------------------------ on the character

def reading(data, pictures, style):
    """The pictures as sheet.py reads them, with the character's own marks: those place the body, and somebody
    may have corrected them by hand."""
    import sheet
    from facet import Marks
    s, m = sheet.Sheet(*pictures), Marks(data)
    s.points(style)
    across = s.s.x1 - m.side_zero if s.s.flipped else m.side_zero - s.s.x0
    s.face.zero, s.side_zero = m.zero - s.f.x0, across * s.k
    s.rows.update({k: m.row(k) - s.f.y0 for k in ("crown", "shoulder", "sole")})
    return s


def masked(own):
    """(the pictures of the character named on the command line, its bare body as built, the masks of its hair).
    own: its style, as sheet.based() gives it."""
    from character import pictured
    from hair_mask import Masks
    from subject import DATA, NAME, OUT
    files = pictured(DATA)
    s = reading(DATA, [np.load(OUT / f"{v}.npy") for v in files if v != "side" or files[v] != files["front"]], own)
    sole, k = s.rows["sole"], DATA["height"] / (s.rows["sole"] - s.rows["crown"])
    project = json.loads((OUT / f"{NAME}.lowpoly.json").read_text("utf8"))
    mesh = project["objects"][0]["mesh"]
    body = np.array(mesh["positions"]).reshape(-1, 3) * (1, -1, 1) / k + (0, sole, 0)
    return s, project, Masks(s, DATA, body, np.array([(f[0], f[i], f[i + 1]) for f in mesh["faces"] for i in range(1, len(f) - 1)]))


def finished(worn, project, style, report):
    """Writes the character with a finished hair that was fitted to its pictures (ready.Worn)."""
    from subject import NAME, OUT
    regions, objects = worn.objects(2, style, "hair_", ("hair", "hair_band", "hair_shade", "hair_light", "hair_dark"))
    project["regions"] = [r for r in project["regions"] if r["id"] not in {n["id"] for n in regions}] + regions
    project["objects"] += objects
    tris, over, path = sum(len(o["mesh"]["faces"]) for o in objects), worn.overlap(), OUT / f"{NAME}_{style}.lowpoly.json"
    path.write_text(json.dumps(project), "utf8")
    report.write_text(json.dumps({"tris": tris, "overlap": over, "ready": worn.name}), "utf8")
    whole = sum(len(f) - 2 for o in project["objects"] for f in o["mesh"]["faces"])
    print(f"finished hair fitted to the picture PASS  {tris} tris in {len(objects)} pieces  whole character {whole}  {worn.name}")
    print("   the hair of the picture is covered: " + "  ".join(f"{v} {n:.3f}" for v, n in over.items()))
    print(f"   {path.name} written")
    return 0


def main():
    import checks
    import ready
    import sheet
    from facet import Marks
    from subject import DATA, NAME, OUT         # the character named on the command line
    style = sys.argv[sys.argv.index("--style") + 1] if "--style" in sys.argv else STYLE
    report = OUT / "hair.json"
    own = sheet.based().get(DATA.get("style"))
    if not DATA.get("dressed") or not own:
        print("ตัวนี้ปั้นจากรูปที่ไม่มีผมและชุด จึงไม่มีผมให้ปั้น")
        report.write_text(json.dumps({"none": True}), "utf8")
        return NOTHING
    s, project, found = masked(own)
    mesh, sole, k = project["objects"][0]["mesh"], s.rows["sole"], DATA["height"] / (s.rows["sole"] - s.rows["crown"])
    if found.bald:
        print("ไม่พบผมในรูป")
        report.write_text(json.dumps({"none": True}), "utf8")
        return NOTHING
    known = found.known()
    marks = Marks(DATA)
    # Tied bunches beside the head are in no finished hair, and they do not lie on the head: those are made anew
    bunches = hair_bunch.found(Views(known))
    worn = None if bunches else ready.Scene(known, project, marks, DATA["height"], sole, s.face.shades(), s.s.flipped).best("hair", DATA["style"], print)
    if worn:
        return finished(worn, project, style, report)
    hair, over = marked(known) if own.get("human") and not bunches else (None, None)
    if not hair:
        hair = (flat if own.get("build") == "facet" else Smooth)(Known(known))
        over = overlap(hair.H.V, hair.parts)
    pieces = hair.parts + ([hair.band["body"]] if hair.band and hair.band["body"] else [])
    bad = [i for i, (_, t) in enumerate(pieces) if any(checks.topology(t)[n] for n in (
        "open_edges", "crowded_edges", "inconsistent_edges", "pinched_vertices"))]

    for r in project["regions"]:
        if r["id"] == "hair":
            r["color"] = hexed(hair.colour)
    if isinstance(hair, Found):
        project["regions"].append({"id": "hair_shade", "name": "Hair.Shade", "tintable": True,
                                   "color": hexed(hair.colour * SHADE)})
    if hair.band:
        project["regions"].append({"id": "hair_band", "name": "Hair.Band", "tintable": True,
                                   "color": hexed(linear(hair.band["colour"]))})
    tris = 0
    for i, (x, t, regions, painted) in enumerate(hair.objects()):
        name, faces = ("Hair_01_fixed", "Hair_01")[i], t.tolist()
        points = np.round((x * (1, -1, 1) + (0, sole, 0)) * k, 6).ravel().tolist()
        thing = {"id": 2 + i, "name": name, "color": "#cccccc", "bone": "Head", "category": "Hair",
                 "position": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1],
                 "mesh": {"positions": points, "faces": faces, "regions": regions}}
        if painted:
            image, uv = png(painted[0]), np.round(painted[1] / SIZE * (1, -1) + (0, 1), 6)
            # Named by what is in it: LowPoly Studio keeps a picture it has seen under its name
            key = f"{NAME}_{style}_{name.lower()}_{hashlib.md5(image.encode()).hexdigest()[:8]}"
            project["images"][key] = image
            thing["paint"] = {"image": key, "size": SIZE, "layout": {"positions": points, "faces": faces,
                                                                     "uvs": uv.reshape(len(uv), -1).tolist()}}
        project["objects"].append(thing)
        tris += len(t)
    path = OUT / f"{NAME}_{style}.lowpoly.json"
    path.write_text(json.dumps(project), "utf8")
    report.write_text(json.dumps({"tris": tris, "overlap": over}), "utf8")
    whole = tris + sum(len(f) - 2 for f in mesh["faces"])
    print(f"hair from the picture {'FAIL' if bad else 'PASS'}  {tris} tris in {len(pieces)} pieces  "
          f"whole character {whole}  not closed: {bad}")
    print("   the hair of the picture is covered: " + "  ".join(f"{v} {n:.3f}" for v, n in over.items()))
    print(f"   {path.name} written, colour {hexed(hair.colour)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.exit(main())
