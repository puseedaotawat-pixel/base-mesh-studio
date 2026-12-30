"""Faceted hair laid by hand, put on a faceted character: out/<id>/<id>_<style>.lowpoly.json.

    python facet_hair.py --character <id> --style <style>       (after facet.py)

characters/<id>/hair/<style>/cage.txt holds the pieces: patches of facets, read from the
hair's picture in the pixels of the character's own picture. Every patch gets a thickness
towards the middle of the head and becomes a closed piece. The hair rides the head
(Hair_01_fixed); its colour is the picture's.

Words of cage.txt besides corners and faces:
    middle <x row column>               of the head, when it is not the usual one
    colour <colour>                     of the hair, measured in the picture
    region <id> <name> <colour>         something else than hair, such as a band
    piece <name> <thickness> [mirror] [in:<region>]
    loft <name> [mirror] [swing] [half] [in:<region>]   a closed body of rings, one ring a line
    ... under:<region>                  facets that look down, where the picture paints the shade
A corner named `n^` says where the inner corner of `n` lies, instead of the thickness.
A ring of one corner is a point. `half`: the rings list the side x >= 0 only, from the back
to the front. `swing`: the piece goes into the object Hair_01, which swings from the head.
"""
import json
import sys

import numpy as np

import checks
import hair_paint
from assemble import hex_color
from cage import orient
from facet import fitted
from subject import CHARACTER_DIR, DATA, NAME, OUT

STYLE = sys.argv[sys.argv.index("--style") + 1] if "--style" in sys.argv else "spiky"
FOLDER = CHARACTER_DIR / "hair" / STYLE
MIDDLE = np.array([0, 108, 664.0])      # of the head, in the cage's own picture


def options(more):
    """(region, swings?, region of the facets that look down) from the words behind a piece's name."""
    said = lambda word, other: next((w[len(word):] for w in more if w.startswith(word)), other)
    return said("in:", "hair"), "swing" in more, said("under:", None)


def downwards(faces, p):
    """Which facets look down; p counts its rows downwards."""
    n = [sum(np.cross(p[f[k]] - p[f[0]], p[f[k + 1]] - p[f[0]]) for k in range(1, len(f) - 1)) for f in faces]
    return [v[1] < -0.2 * np.linalg.norm(v) for v in n]


def words(text):
    """The settings: {"middle": ..., "colour": ..., "region": [...]} and the text without them."""
    found, rest = {"region": []}, []
    for line in text.splitlines():
        v = line.split()
        if v and v[0] == "middle":
            found["middle"] = np.array(v[1:4], float)
        elif v and v[0] == "colour":
            found["colour"] = v[1]
        elif v and v[0] == "region":
            found["region"].append(v[1:4])
        else:
            rest.append(line)
    return found, "\n".join(rest)


def loft(rings, half):
    """Points and faces of a closed body from its rings."""
    if half:
        rings = [r + [q * (-1, 1, 1) for q in reversed(r) if q[0]] for r in rings]
    p, at = [], []
    for r in rings:
        at.append(list(range(len(p), len(p) + len(r))))
        p += r
    p, faces = np.array(p, float), []
    for one, two in zip(at, at[1:]):
        middle = p[one + two].mean(0)
        n = max(len(one), len(two))
        for i in range(n):
            j = (i + 1) % n
            if len(one) == 1 or len(two) == 1:
                faces.append([one[i], one[j], two[0]] if len(two) == 1 else [one[0], two[j], two[i]])
                continue
            a, b, c, d = one[i], one[j], two[j], two[i]
            # Fold the four corners outwards
            far = [np.linalg.norm((p[s] + p[t]) / 2 - middle) for s, t in ((a, c), (b, d))]
            faces += [[a, b, c], [a, c, d]] if far[0] > far[1] + 1e-9 else [[a, b, d], [b, c, d]]
    return p, orient(faces + [r for r in (at[0], at[-1]) if len(r) > 2], p * (1, -1, 1))


def read(text):
    """[(name, thickness, {corner: [x, row, column]}, faces)], both halves of a mirrored piece in one."""
    pieces, shared, now = [], {}, None
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line or line == "corners":
            continue
        if line.startswith("piece "):
            _, name, thick, *more = line.split()
            now = [name, float(thick), {}, [], "mirror" in more, options(more)]
            pieces.append(now)
        elif line.startswith("loft "):
            _, name, *more = line.split()
            now = [name, None, [], "half" in more, "mirror" in more, options(more)]
            pieces.append(now)
        elif now is not None and now[1] is None:
            now[2].append(list(np.array(line.split(), float).reshape(-1, 3)))
        elif line.startswith("="):
            now[3] += [f.split() for f in line[1:].split("/")]
        else:
            v = line.split()
            for i in range(0, len(v), 4):
                table = shared if now is None else now[2]
                if v[i] in table:
                    raise ValueError(f"corner {v[i]} is listed twice")
                table[v[i]] = np.array(v[i + 1:i + 4], float)
    out = []
    for name, thick, own, faces, mirror, kind in pieces:
        if thick is None:
            sides = ((name, 1), (name + "_l", -1)) if mirror else ((name, 1),)
            out += [(title, None, [[q * (s, 1, 1) for q in r] for r in own], faces, kind) for title, s in sides]
            continue
        faces = [[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)]       # hardly any is level
        table = {**shared, **own}
        points = {n: table[n] for f in faces for n in f}
        points.update({n + "^": table[n + "^"] for n in list(points) if n + "^" in table})
        if mirror:
            other = {n: n if points[n.rstrip("^")][0] == 0 else "-" + n for n in points}
            points.update({other[n]: q * (-1, 1, 1) for n, q in list(points.items())})
            faces = faces + [[other[n] for n in f] for f in faces]
            # A patch that does not reach the middle is two pieces
            if all(other[n] != n for n in other):
                half = len(faces) // 2
                out += [(name + side, thick, points, part, kind) for side, part in (("_r", faces[:half]), ("_l", faces[half:]))]
                continue
        out.append((name, thick, points, faces, kind))
    return out


def solid(thick, points, faces, middle):
    """The patch, the same patch `thick` further in, and a rim between them."""
    names = list(dict.fromkeys(n for f in faces for n in f))
    outer = {n: i for i, n in enumerate(names)}
    p = [points[n] for n in names]
    seen = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            seen.setdefault(frozenset((a, b)), []).append((a, b))
    if crowded := [tuple(e) for e, v in seen.items() if len(v) > 2]:
        raise ValueError(f"more than two faces at {crowded}")
    rim = [e[0] for e in seen.values() if len(e) == 1]
    edge = {n for e in rim for n in e}
    inner = {}
    for n in names:
        if n + "^" in points:
            inner[n] = len(p)
            p.append(points[n + "^"])
        elif n.endswith("*") and n in edge:
            inner[n] = outer[n]
        elif n.endswith("*"):           # a whole spike: hollow up to near its point
            beside = [points[a] for e in seen for a in e if n in e and a != n]
            inner[n] = len(p)
            p.append(points[n] * 0.4 + np.mean(beside, 0) * 0.6)
        else:
            way = middle - points[n]
            inner[n] = len(p)
            p.append(points[n] + way / np.linalg.norm(way) * thick)
    out = [[outer[n] for n in f] for f in faces] + [[inner[n] for n in f] for f in faces]
    for a, b in rim:
        ring = list(dict.fromkeys((outer[a], outer[b], inner[b], inner[a])))
        out.append(ring)
    p = np.array(p)
    return p, orient(out, p * (1, -1, 1))


def colour(a):
    """The hair's colour in its picture: the warm dark reds, as bright as the lit parts."""
    c = a.reshape(-1, 3).astype(float)
    c = c[(c[:, 0] - c[:, 2] > 55) & (c[:, 0] > 1.45 * c[:, 1])]
    base = np.median(c, 0)
    return base / base.sum() * np.percentile(c.sum(1), 72)


def main():
    pictures = {v: np.load(OUT / f"{v}.npy") for v in ("front", "side")}
    fit = fitted(DATA, pictures)[0]
    m = fit.b
    k = DATA["height"] / (m.row("sole") - m.crown)
    project = json.loads((OUT / f"{NAME}.lowpoly.json").read_text("utf8"))
    body = np.array(project["objects"][0]["mesh"]["positions"]).reshape(-1, 3)
    low = -m.row("sole")
    said, text = words((FOLDER / "cage.txt").read_text("utf8"))
    middle = said.get("middle", MIDDLE)
    parts, bad = {False: ([], [], []), True: ([], [], [])}, []       # what rides the head, what swings
    for name, thick, corners, patch, (region, swings, under) in read(text):
        points, faces, regions = parts[swings]
        p, own = loft(corners, patch) if thick is None else solid(thick, corners, patch, middle)
        t = checks.topology(np.array([(f[0], f[i], f[i + 1]) for f in own for i in range(1, len(f) - 1)]))
        if any(t[n] for n in ("open_edges", "crowded_edges", "inconsistent_edges", "pinched_vertices")) or t["parts"] != 1:
            bad.append(name)
        at = sum(len(q) for q in points)
        points.append(p)
        faces += [[at + i for i in f] for f in own]
        regions += [under if low_side else region for low_side in downwards(own, p * (1, -1, 1))] if under else [region] * len(own)
    parts = [(np.round((np.array([fit.head(*q) for q in np.concatenate(points)]) * (1, -1, 1) - (0, low, 0)) * k, 6), faces, regions)
             for points, faces, regions in parts.values() if faces]
    points = np.concatenate([p for p, _, _ in parts])
    tris = sum(len(f) - 2 for _, faces, _ in parts for f in faces)
    bare = sum(len(f) - 2 for f in project["objects"][0]["mesh"]["faces"])
    print(f"faceted hair {'FAIL' if bad else 'PASS'}  {tris} tris  whole character {bare + tris}  not closed: {bad}")
    print(f"   top of the hair {points[:, 1].max():.3f} m, of the head {body[:, 1].max():.3f} m")
    tone = said.get("colour") or hex_color(colour(hair_paint.read(next(FOLDER.glob("image.*")))))
    for r in project["regions"]:
        if r["id"] == "hair":
            r["color"] = tone
    project["regions"] += [{"id": i, "name": title, "color": c, "tintable": True} for i, title, c in said["region"]]
    for i, (points, faces, regions) in enumerate(parts):
        project["objects"].append({
            "id": 2 + i, "name": ("Hair_01_fixed", "Hair_01")[i], "color": "#cccccc", "position": [0, 0, 0], "rotation": [0, 0, 0],
            "scale": [1, 1, 1], "bone": "Head", "category": "Hair",
            "mesh": {"positions": points.ravel().tolist(), "faces": faces, "regions": regions}})
    path = OUT / f"{NAME}_{STYLE}.lowpoly.json"
    path.write_text(json.dumps(project), "utf8")
    print(f"   {path.name} written, colour {tone}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.exit(main())
