"""Stage 6: put the new head on the chibi body and write a LowPoly Studio project.

    python make_head.py chibi_girl  &&  python join.py
    blender -b --factory-startup -P render_character.py

Reads models_src/chibi_girl.lowpoly.json (made by tools/chibi, never changed)
and writes out/chibi_girl/chibi_girl_newhead.lowpoly.json with only the body's head replaced.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

import checks
import outline
from mesher import Mesh
from subject import FLOOR, NAME, OUT, SCALE as S, SIDE_Z, picture
from refine import refine
from template import (NECK_RING, NX, NY, NZ, assess, build_half, load_head, mirror, show, wrap)

SOURCE = Path(__file__).parents[2] / "models_src" / "chibi_girl.lowpoly.json"
NECK_ROW = 304        # the body's top ring of 20 points, just under the old head


def rows(p):
    return FLOOR - p[:, 1] / S


def head_with_neck():
    face, whole, ears = load_head()
    half = build_half(face, whole, ears, neck=True)
    p, pinned, quads, twin = mirror(half)
    used = np.zeros(len(p), bool)
    used[quads] = True
    if not used.all():
        raise ValueError("points without faces")
    p = wrap(p, pinned, quads, twin, whole)
    points = outline.measure_head(picture())
    rim = [half.names["ear", n] for n in range(10)]
    p = refine(p, quads, twin, rim, points)
    right = [half.names[i, NY, k] for i, k in NECK_RING]
    ring = right + [int(twin[i]) for i in right[-2:0:-1]]     # 0, 18, 36 ... 342 degrees
    # mirror() lists the quads of the +X half first, then their mirror images
    return p, quads, ring, scalp(half) * 2, whole, points


def scalp(half):
    """Which quads of the half head take the hair's colour. Whole rows of cells,
    so the hairline is a clean edge: crown, back, nape and the side above the ear."""
    names = list(half.names)
    out = []
    for q in half.quads:
        c = [names[i] for i in q]
        if not all(isinstance(n[0], int) for n in c):
            out.append(False)          # eye, mouth or ear
            continue
        j, k = (min(n[a] for n in c) for a in (1, 2))
        front = all(n[2] == NZ for n in c)
        below = all(n[1] == NY for n in c)
        side = all(n[0] == NX for n in c)
        out.append(not front and not below and (not side or k == 0 or (j < 3 and k < 4)))
    return out


def triangles(faces):
    return np.array([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)])


def ring_order(p, ids):
    """Clockwise from the front, +X first: the order of the neck ring."""
    c = p[ids].mean(0)
    a = np.arctan2(p[ids, 0] - c[0], p[ids, 2] - c[2]) % (2 * np.pi)
    a[a > 2 * np.pi - 1e-3] = 0
    return [ids[i] for i in np.argsort(a)]


def join(body, head, quads, ring, is_hair):
    p = np.array(body["positions"]).reshape(-1, 3)
    neck = [int(i) for i in np.nonzero((np.abs(rows(p) - NECK_ROW) < 0.01)
                                       & (np.abs(p[:, 0]) < 25 * S))[0]]
    if len(neck) != 20:
        raise ValueError(f"expected 20 neck points, found {len(neck)}")
    neck = ring_order(p, neck)
    keep = [i for i, f in enumerate(body["faces"]) if rows(p[f]).min() > NECK_ROW - 0.5]
    faces = [body["faces"][i] for i in keep]
    regions = [body["regions"][i] for i in keep]

    n = len(p)
    p = np.concatenate([p, head])
    faces += (quads + n).tolist()
    regions += ["hair" if h else "skin" for h in is_hair]
    for i in range(20):
        j = (i + 1) % 20
        faces.append([neck[i], neck[j], ring[j] + n, ring[i] + n])
        regions.append("skin")
    used = sorted({i for f in faces for i in f})
    new = {o: k for k, o in enumerate(used)}
    return p[used], [[new[i] for i in f] for f in faces], regions


def inside_mesh(points, p, tris):
    """Winding number test: is each point inside a closed mesh?"""
    out = np.zeros(len(points))
    a, b, c = (p[tris[:, i]] for i in range(3))
    for i, q in enumerate(points):
        u, v, w = a - q, b - q, c - q
        lu, lv, lw = (np.linalg.norm(x, axis=1) for x in (u, v, w))
        top = (u * np.cross(v, w)).sum(1)
        low = lu * lv * lw + (u * v).sum(1) * lw + (v * w).sum(1) * lu + (w * u).sum(1) * lv
        out[i] = 2 * np.arctan2(top, low).sum() / (4 * np.pi)
    return out > 0.5


def crossings(p, tris, only=None):
    """Middles of triangles whose edges pierce another triangle of the mesh.
    only: numbers of the triangles whose edges are looked at."""
    a, b, c = (p[tris[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    found = []
    for i in range(len(tris)) if only is None else only:
        t = tris[i]
        near = np.nonzero((lo <= hi[i]).all(1) & (hi >= lo[i]).all(1)
                          & ~np.isin(tris, t).any(1))[0]
        for m in range(3):
            q, r = p[t[m]], p[t[(m + 1) % 3]]
            low = (normal[near] * (r - q)).sum(1)
            s = (normal[near] * (a[near] - q)).sum(1) / np.where(abs(low) < 1e-15, np.inf, low)
            x = q + s[:, None] * (r - q)
            inside = (s > 0) & (s < 1)
            for u, v in ((a, b), (b, c), (c, a)):
                inside &= (np.cross(v[near] - u[near], x - u[near]) * normal[near]).sum(1) > 0
            if inside.any():
                found.append(p[t].mean(0))
                break
    return found


def object_points(o):
    p = np.array(o["mesh"]["positions"]).reshape(-1, 3)
    extra = [p[f].mean(0) for f in o["mesh"]["faces"]]
    return np.concatenate([p, extra])


def main():
    project = json.loads(SOURCE.read_text("utf8"))
    before = copy.deepcopy(project["objects"][0]["mesh"])
    head, quads, ring, is_hair, whole, points = head_with_neck()
    r, _ = assess(head, quads, whole, points)
    show("head with open neck (20 open edges expected)", r)

    p, faces, regions = join(before, head, quads, ring, is_hair)
    project["objects"][0]["mesh"] = {
        "positions": [round(float(v), 6) for v in p.ravel()], "faces": faces, "regions": regions}
    p = np.round(p, 6)
    tris = triangles(faces)
    old_p = np.array(before["positions"]).reshape(-1, 3)
    old_t = triangles(before["faces"])

    print("\n                         old body   new body")
    a, b = checks.topology(old_t), checks.topology(tris)
    for k in a:
        print(f"  {k:22}{a[k]:9}{b[k]:11}")
    vol = lambda p, t: (p[t[:, 0]] * np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6
    print(f"  {'volume (litres)':22}{vol(old_p, old_t) * 1000:9.2f}{vol(p, tris) * 1000:11.2f}")
    print(f"  {'triangles':22}{len(old_t):9}{len(tris):11}")
    ok = not any(b[k] for k in ("open_edges", "crowded_edges", "inconsistent_edges",
                                "pinched_vertices")) and b["parts"] == 1

    print("\nParts worn on the head: points inside the head (old head -> new head)")
    for o in project["objects"][1:4]:
        q = object_points(o)
        was, now = inside_mesh(q, old_p, old_t), inside_mesh(q, p, tris)
        d = checks.surface_distance(q[now], whole) / S if now.any() else np.zeros(1)
        print(f"  {o['name']:20}{len(q):5} points: {was.sum():4} -> {now.sum():4}, "
              f"deepest now {d.max():.1f} px")
    for name, (v, f) in {"old body": (old_p, old_t), "new body": (p, tris)}.items():
        hits = crossings(v, f)
        where = [f"({x / S:.0f}, {FLOOR - y / S:.0f}, {z / S + SIDE_Z:.0f})" for x, y, z in hits]
        print(f"Triangles passing through each other, {name}: {len(hits)} {' '.join(where[:8])}")
    print("Scalp-coloured faces on the new head:",
          f"{regions.count('hair')} of {len(quads)} quads")

    total = sum(len(f) - 2 for o in project["objects"] for f in o["mesh"]["faces"])
    print(f"\nWhole character: {total} triangles (limit 5,000)")
    path = OUT / "chibi_girl_newhead.lowpoly.json"
    path.write_text(json.dumps(project), "utf8")
    print("PASS" if ok else "FAIL", path.name)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
