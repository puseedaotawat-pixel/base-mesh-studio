"""Evens out the lower face of a smooth base, once; every character in its style then begins with it.

    python smooth_face.py <style> ...     rewrites mesh_<style>.json (mesh_base.py does it to a new one)

The skin round the mouth lies on one bent plate (no thin triangle there catches the light as a line), and
a small nose becomes a button with rings of corners. Lengths in units: from the eyes to the chin.
"""
import json
import sys

import numpy as np

import character

ASIDE = 0.5             # how far from the middle the plate goes
CHIN = 0.67             # the lowest corner of the profile that still lies this share of the nose's tip ahead is the chin: there it ends
BUTTON = 0.2, 0.15       # half the width and the height of a button
STEPS = 4               # corners round half of it, less one
ROUND = 0.58, 0.75      # its inner ring: how far out, and how high up


def plate(at, z, where):
    """The least bent surface through heights `z` over the places `at`, over other places."""
    def bend(a, b):
        r = ((a[:, None] - b) ** 2).sum(2)
        return r * np.log(np.maximum(r, 1e-12))
    # The other half of the face as well: the surface is level across the middle
    side = at[:, 0] > 1e-6
    at, z = np.concatenate([at, at[side] * (-1, 1)]), np.concatenate([z, z[side]])
    n, one = len(at), lambda a: np.c_[np.ones(len(a)), a]
    m = np.zeros((n + 3, n + 3))
    m[:n, :n], m[:n, n:], m[n:, :n] = bend(at, at), one(at), one(at).T
    w = np.linalg.solve(m, np.r_[z, 0, 0, 0])
    return bend(where, at) @ w[:n] + one(where) @ w[n:]


def ball(row, half, height, skin):
    """The corners of a button in the middle of the face: its rim, its inner ring (both from the top down) and its tip.
    `half`: half its width and height; `height`: how far it stands out of `skin`, which tells how far ahead the face lies at places."""
    turn, out = np.linspace(0, np.pi, STEPS + 1), []
    for wide, up in ((1, 0), ROUND, (0, 1)):
        at = np.stack([half[0] * wide * np.sin(turn), row - half[1] * wide * np.cos(turn)], 1)
        at[[0, -1], 0] = 0
        out += [np.array([*q, z + up * height]) for q, z in zip(at, skin(at))][:None if wide else 1]
    return out


def fuller(p, faces, may):
    """Of every two triangles in `faces` (those numbered in `may`) the shared line goes across the other way
    where that makes them less thin or the fold between them flatter."""
    def corner(a, b, c):
        v, w = p[a] - p[c], p[b] - p[c]
        return np.arccos(np.clip(v @ w / max(np.linalg.norm(v) * np.linalg.norm(w), 1e-12), -1, 1))
    across = lambda a, b, c: np.cross(p[b] - p[a], p[c] - p[a])
    side = lambda a, b, c: across(a, b, c)[2]

    def fold(f, g):
        n, m = across(*f), across(*g)
        return np.arccos(np.clip(n @ m / max(np.linalg.norm(n) * np.linalg.norm(m), 1e-12), -1, 1))
    for _ in range(50):
        of, done = {}, True
        for i in may:
            f = faces[i]
            for a, b in zip(f, f[1:] + f[:1]):
                of.setdefault((a, b), i)
        for (a, b), i in list(of.items()):
            j = of.get((b, a))
            if j is None or j <= i or (p[a, 0] == 0 and p[b, 0] == 0):
                continue
            c, d = (next(k for k in faces[q] if k not in (a, b)) for q in (i, j))
            thin = corner(a, b, c) + corner(a, b, d) - np.pi
            if thin + fold((a, b, c), (b, a, d)) - fold((a, d, c), (d, b, c)) > .05 and side(a, d, c) * side(d, b, c) > 0 and not {(c, d), (d, c)} & set(of):
                faces[i], faces[j], done = [a, d, c], [d, b, c], False
                break
        if done:
            return


def smooth(own, button):
    """`own`: what mesh_<style>.json holds; it is changed. `button`: whether its nose becomes one."""
    mesh, marks = own["mesh"], own["points"]
    row = lambda k: np.mean([v[1] for s, v in marks[k].items() if s != "side"])
    eyes, u = row("iris"), row("chin") - row("iris")
    p = (np.array(mesh["points"]) - (0, eyes, 0)) / u
    faces, parts, regions = mesh["faces"], mesh["parts"], mesh["regions"]
    head = sorted({i for f, part in zip(faces, parts) if part == "head" for i in f if i < len(p)} - set(mesh["ear"]))
    x, y, z = p.T
    front = [i for i in head if z[i] > .5 * z[head].max()]
    middle = sorted((i for i in front if x[i] == 0), key=lambda i: y[i])
    tip = max((i for i in middle if 0 < y[i] < .5), key=lambda i: z[i])
    k = middle.index(tip)
    over, under = middle[k - 1], middle[k + 1]
    chin = max((i for i in middle if z[i] > CHIN * z[tip]), key=lambda i: y[i])
    ahead = lambda i: y[i] < y[chin] + .01 and z[i] > z[chin] - .12
    beside = lambda i, near: next(j for f in faces if i in f and near in f for j in f if j not in (i, near) and x[j] > 0 and (len(f) == 3 or abs(f.index(j) - f.index(i)) in (1, len(f) - 1)))
    wing = beside(tip, over)
    nose = {tip, over, under, wing, beside(over, tip), beside(under, tip)}

    first = min(y[i] for i in nose) - .01 if button else (y[under] + .02)
    plain = [i for i in front if x[i] < ASIDE and first < y[i] and ahead(i) and (button or i not in nose)]
    held = [i for i in front if i not in plain and x[i] < 2 * ASIDE and i not in nose - set(middle if not button else ())]
    held += [i for i in middle if i in plain and i not in nose]          # the profile stays
    plain = [i for i in plain if i not in held]
    # Beside the chin the jaw may draw the plate in: what it would move far stays
    beside_chin = [i for i in plain if y[i] > y[chin] - .05]
    if beside_chin:
        drawn = np.abs(plate(p[held][:, :2], z[held], p[beside_chin, :2]) - z[beside_chin])
        kept = [i for i, far in zip(beside_chin, drawn) if far > .06]
        held, plain = held + kept, [i for i in plain if i not in kept]
    skin = lambda xy: plate(p[held][:, :2], z[held], np.atleast_2d(np.asarray(xy, float)))
    if button:
        (rx, ry), c, high = BUTTON, y[tip], z[tip]
        for i in nose - {tip, wing}:                 # room for it
            p[i, 1] = c - ry - .07 if y[i] < c else c + ry + .045
    p[plain, 2] = skin(p[plain, :2])
    if not button:
        out = p
    else:
        gone = [i for i, f in enumerate(faces) if tip in f or wing in f]
        turned = lambda f: np.sign(sum(p[a, 0] * p[b, 1] - p[b, 0] * p[a, 1] for a, b in zip(f, f[1:] + f[:1])))
        sign, region = turned(faces[gone[0]]), regions[gone[0]]
        # The edge of the hole, from the middle above the nose round to the middle below it
        after = {a: b for i in gone for a, b in zip(faces[i], faces[i][1:] + faces[i][:1])
                 if not any(a in faces[j] and b in faces[j] for j in gone if j != i) and (x[a] > 0 or x[b] > 0)}
        after = after if over in after else {b: a for a, b in after.items()}
        rim = [over]
        while rim[-1] != under:
            rim.append(after[rim[-1]])
        n = len(p)
        *new, top = ball(c, (rx, ry), high - skin([(0, c)])[0], skin)
        p[tip], p[wing] = top, new.pop()             # the old wing is the last of the inner ring
        p = np.concatenate([p, new])
        spots = [*range(n, len(p)), wing]
        rings = spots[:STEPS + 1], spots[STEPS + 1:]
        mesh["button"] = [*spots, tip]
        lie = lambda a, b: np.hypot(*((p[a, :2] - p[b, :2])))
        sewn = [[tip, a, b] for a, b in zip(rings[1], rings[1][1:])] + [[a, b, d, e] for a, b, d, e in zip(rings[0], rings[0][1:], rings[1][1:], rings[1])]
        i = j = 0
        while i < len(rim) - 1 or j < STEPS:         # a strip of triangles, always over the shorter line
            a, b = rim[i], rings[0][j]
            if j == STEPS or i < len(rim) - 1 and lie(rim[i + 1], b) <= lie(a, rings[0][j + 1]):
                sewn.append([a, rim[i + 1], b])
                i += 1
            else:
                sewn.append([a, rings[0][j + 1], b])
                j += 1
        sewn = [f if turned(f) == sign else f[::-1] for f in sewn]
        more = len(p) - n
        old = [[q + more if q >= n else q for q in f] for i, f in enumerate(faces) if i not in gone]       # the arm's corners are counted after these
        mesh["faces"] = old + sewn
        mesh["parts"] = [q for i, q in enumerate(parts) if i not in gone] + ["head"] * len(sewn)
        mesh["regions"] = [q for i, q in enumerate(regions) if i not in gone] + [region] * len(sewn)
        out = p
    # Triangles instead of the faces that touch the plate
    flat, area = set(plain), []
    for i, f in enumerate(list(mesh["faces"])):
        if mesh["parts"][i] == "head" and flat & set(f) and max(f) < len(out):
            area.append(i)
            for a, b in zip(f[2:], f[3:]):
                area.append(len(mesh["faces"]))
                mesh["faces"].append([f[0], a, b])
                mesh["parts"].append("head")
                mesh["regions"].append(mesh["regions"][i])
            mesh["faces"][i] = f[:3]
    fuller(out, mesh["faces"], area)
    mesh["points"] = np.round(out * u + (0, eyes, 0), 3).tolist()
    own["smoothed"] = True
    return own


def main():
    for style in sys.argv[1:]:
        file = character.HERE / f"mesh_{style}.json"
        own = json.loads(file.read_text("utf8"))
        if own.get("smoothed"):
            print(f"{file.name}: smooth already")
            continue
        before = len(own["mesh"]["faces"])
        smooth(own, style.startswith("chibi"))
        file.write_text(json.dumps(own, separators=(",", ":")), "utf8")
        print(f"{file.name}: {before} -> {len(own['mesh']['faces'])} faces")


if __name__ == "__main__":
    main()
