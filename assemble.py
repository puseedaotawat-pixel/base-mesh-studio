"""Join head and body into one skin and write a LowPoly Studio project.

    python assemble.py --character <id>        (after make_head.py and body.py)

Writes out/<id>/<id>.lowpoly.json: one object "Body" with the joint lines of
Studio's Rig as One Mesh and the drawn face as Face Image.
"""
import base64
import hashlib
import json
import struct
import sys
import zlib

import numpy as np

import character
import checks
import subject
import template
from body import metres, triangles
from join import crossings
from refine import refine
from subject import CHIN, DATA, FLOOR, FRONT_X, NAME, OUT, SCALE as S, SIDE_Z, front, side

N = 20


# ------------------------------------------------------------------ the neck

def neck_profile():
    """The neck in the side view above the body's top slice: (row, back) from the
    nape down and (row, front) from the jaw down."""
    a = subject.picture().astype(int)
    far = np.abs(a - np.median(a[:60].reshape(-1, 3), 0)).max(2)
    solid = far > subject.extra("threshold", np.median(far[100:180, 263:343]) / 2)
    end = int(front("neck")[1]) + 2
    ends = {y: np.nonzero(solid[y, 540:800])[0][[0, -1]] + (540, 541) for y in range(230, end)}
    deepest = max(ends[y][0] for y in range(230, CHIN))
    nape = next(y for y in ends if ends[y][0] > deepest - 4)
    back = np.array([(y + 0.5, ends[y][0]) for y in range(nape, end)], float)
    # Below the chin the front edge runs back to the neck, then down it
    first = CHIN + 1 + int(np.argmin([ends[y][1] for y in range(CHIN + 1, end)]))
    ahead = np.array([(y + 0.5, ends[y][1]) for y in range(min(first, end - 1), end)], float)
    return back, ahead


def settle(p, quads, twin, whole, held, hollow, rounds=40):
    """Where triangles are folded over or pierce each other, even out the points
    round them along the sculpture. Nothing else moves. hollow: points inside the
    ears, which may leave the sculpture: a shallower ear is better than a torn one."""
    tris = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    links = np.concatenate([np.array(quads)[:, [i, (i + 1) % 4]] for i in range(4)])
    links = np.unique(np.concatenate([links, links[:, ::-1]]), axis=0)
    count = np.maximum(np.bincount(links[:, 0], minlength=len(p)), 1)[:, None]

    def faulty(q, some):
        out = np.zeros(len(tris), bool)
        a, b, c = (q[tris[some, i]] for i in range(3))
        pierced = {tuple(m) for m in crossings(q, tris, some)}
        out[some] = (((np.cross(b - a, c - a) * whole.gradient((a + b + c) / 3)).sum(1) <= 0)
                     | [tuple(q[tris[i]].mean(0)) in pierced for i in some])
        return out
    every = np.arange(len(tris))
    on = np.ones(len(p), bool)
    on[hollow] = False
    bad, near, fixed = faulty(p, every), np.zeros(len(p), bool), np.zeros(len(p), bool)
    fixed[held] = True
    best, least = p, bad.sum()
    for _ in range(rounds):
        if not bad.any():
            break
        near[tris[bad]] = True
        near |= near[twin]
        move = near & ~fixed
        total = np.zeros_like(p)
        np.add.at(total, links[:, 0], p[links[:, 1]])
        p = np.where(move[:, None], (p + total / count) / 2, p)
        p[move & on] = template.project(whole, p[move & on], 4)
        p = np.where(move[:, None], (p + p[twin] * (-1, 1, 1)) / 2, p)
        bad = faulty(p, np.nonzero(move[tris].any(1))[0])   # the others did not move
        if not bad.any():
            bad = faulty(p, every)
        if bad.sum() < least:
            best, least = p, bad.sum()
    return best


def folded(p, tris, whole):
    """Which triangles face into the head."""
    a, b, c = (p[tris[:, i]] for i in range(3))
    return (np.cross(b - a, c - a) * whole.gradient((a + b + c) / 3)).sum(1) <= 0


def cut_well(p, quads, whole):
    """Faces are cut in two from their first corner: where that folds a half over
    and the other cut does not, start from the next corner."""
    other = np.roll(quads, -1, axis=1)
    halves = lambda q: folded(p, q[:, [0, 1, 2]], whole) + 0 + folded(p, q[:, [0, 2, 3]], whole)
    return np.where((halves(other) < halves(quads))[:, None], other, quads)


def head_with_neck(ring):
    """The low-poly head again, with an opening of 20 points for the neck."""
    back, ahead = neck_profile()
    width = np.abs(ring[:, 0]).max() / S
    template.NECK = (width, back[0, 1] + 1, ahead[0, 1])
    print(f"neck opening: half width {width:.1f}, columns {template.NECK[1]:.1f} to {template.NECK[2]:.1f}")

    def finished(leaning):
        p, _, _, half, quads, twin, whole, points = template.lay_out(neck=True, layouts=(leaning,))
        rim = [half.names["ear", n] for n in range(10)]
        p = refine(p, quads, twin, rim, points)
        opening = [half.names[i, template.NY, k] for i, k in template.NECK_RING]
        hollow = [i for n, i in half.names.items() if n[0] in ("concha", "bowl")]
        both = lambda some: some + [int(twin[i]) for i in some]
        # The drawn rim of the ear only gives way where nothing else helps
        for held in (rim + opening, opening):
            p = settle(p, quads, twin, whole, both(held), both(hollow))
            cut = cut_well(p, quads, whole)
            tris = triangles(cut.tolist())
            faults = len(crossings(np.round(p, 6), tris)) + int(folded(p, tris, whole).sum())
            if not faults:
                break
        return faults, p, half, cut, twin, whole, points
    # The plain ear runs smoother into the cheek: the other one only where it fails
    head = None
    for leaning in template.LAYOUTS:
        if head is None or head[0]:
            head = min(filter(None, (head, finished(leaning))), key=lambda h: h[0])
    faults, p, half, quads, twin, whole, points = head
    print(f"ear finished {'leaning' if half.leaning else 'plain'}, faults {faults}")
    right = [half.names[i, template.NY, k] for i, k in template.NECK_RING]
    r, _ = template.assess(p, quads, whole, points)
    t = r["topology"]
    r["ok"] = (t["open_edges"] == N and t["parts"] == 1 and not r["geometry"]["inward_faces"]
               and not any(t[k] for k in ("crowded_edges", "inconsistent_edges", "pinched_vertices")))
    r["geometry"]["inward_faces"], r["ok"] = faults, r["ok"] and not faults
    template.show("head with open neck (20 open edges expected)", r)
    return p, quads, right + [int(twin[i]) for i in right[-2:0:-1]], back, ahead, r


def bridge(top, bottom, back, ahead):
    """Slices between the head's opening and the body's top slice, following the
    drawn nape and throat."""
    rows = lambda q: FLOOR - q[:, 1] / S
    n = int(round((rows(bottom) - rows(top)).mean() / 22)) - 1
    c = np.cos(2 * np.pi * np.arange(N) / N)
    out = []
    for i in range(1, max(n, 0) + 1):
        q = top + (bottom - top) * i / (n + 1)
        for line, at, sign in ((back, N // 2, -1), (ahead, 0, 1)):
            y = rows(q)[at]
            if line[0, 0] <= y <= line[-1, 0]:
                miss = np.interp(y, line[:, 0], line[:, 1]) - (q[at, 2] / S + SIDE_Z)
                q[:, 2] += miss * S * np.maximum(sign * c, 0)
        out.append(q)
    return out


# ------------------------------------------------------------------ the joints

def cuts(p, parts, x_shoulder, mark=front):
    """Joint lines in the front view, metres. The child part lies left of each."""
    q = np.stack([p[:, 0] / S, FLOOR - p[:, 1] / S], 1)
    line = lambda *pts: [[round(float(x) * S, 6), round(float(FLOOR - y) * S, 6)] for x, y in pts]
    neck, waist, crotch = mark("neck"), mark("waist"), mark("crotch")
    out = [dict(joint="Neck", name="Head", parent="Hips", optional=True,
                points=line((-55, (neck[1] + CHIN) / 2), (55, (neck[1] + CHIN) / 2)))]
    arm = parts == "arm"
    x_all, y_all = np.abs(q[:, 0]), q[:, 1]

    def upright(x):
        """A line across the arm at x, reaching well past it above and below."""
        near = (arm | (parts == "hand")) & (np.abs(x_all - x) < 25 + 0.25 * x)
        lo, hi = y_all[near].min(), y_all[near].max()
        return (x, lo - 0.4 * (hi - lo)), (x, hi + 0.25 * (hi - lo))
    # Just under the lowest point between the legs: points on the middle line stay with the hips
    middle = (x_all < 0.5) & (y_all > waist[1])
    hip_top = y_all[middle].max() + 0.03 * (crotch[1] - waist[1])
    outer = 1.15 * mark("hip")[0]
    limb = lambda key: x_all[np.isin(parts, ("leg", "foot")) & (np.abs(y_all - mark(key)[1]) < 40)].max() * 1.12
    knee, ankle = mark("knee")[1], mark("ankle")[1]
    for joint, name, parent, pts in (
            ("Shoulder", "UpperArm", "Hips", upright(x_shoulder)),
            ("Elbow", "Forearm", "UpperArm", upright(mark("elbow")[0])),
            ("Wrist", "Hand", "Forearm", upright(mark("wrist")[0])),
            ("Hip", "Thigh", "Hips", ((outer, hip_top - 0.5 * outer), (0, hip_top), (0, FLOOR + 10))),
            ("Knee", "Shin", "Thigh", ((limb("knee"), knee), (0.5, knee))),
            ("Ankle", "Foot", "Shin", ((limb("ankle"), ankle), (0.5, ankle)))):
        for s in "LR":
            v = pts if s == "L" else [(-x, y) for x, y in reversed(pts)]
            out.append(dict(joint=f"{joint}.{s}", name=f"{name}.{s}",
                            parent=parent if parent == "Hips" else f"{parent}.{s}", points=line(*v)))
    w = 1.35 * waist[0]
    return out + [dict(joint="Waist", name="Chest", parent="Hips", points=line((-w, waist[1]), (w, waist[1])))]


# ------------------------------------------------------------------ colours and face

def png(a):
    h, w, _ = a.shape
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    raw = b"".join(b"\0" + row.tobytes() for row in a)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def hex_color(c):
    return "#" + "".join(f"{int(round(v)):02x}" for v in c)


def sample(a, u, v):
    """Smooth (Catmull-Rom) reading of a picture at pixel positions."""
    u, v = u - 0.5, v - 0.5
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)

    def weights(t):
        return [((-t + 2) * t - 1) * t / 2, ((3 * t - 5) * t * t + 2) / 2,
                ((-3 * t + 4) * t + 1) * t / 2, (t - 1) * t * t / 2]
    wu, wv = weights(u - i), weights(v - j)
    out = 0
    for m in range(4):
        for n in range(4):
            out = out + (wu[m] * wv[n])[..., None] * a[np.clip(j + n - 1, 0, a.shape[0] - 1),
                                                       np.clip(i + m - 1, 0, a.shape[1] - 1)]
    return np.clip(out, 0, 255)


def face_image(raw, skin):
    """Eyes, brows, nose and mouth lifted off the drawing: what differs from the
    skin colour, on a clear background. Returns the PNG, its centre and size (m)."""
    half = max(front("eye_outer")[0], front("brow_outer")[0]) + 16
    top = min(front("brow_inner")[1], front("brow_outer")[1]) - 14
    bottom = front("mouth_middle")[1] + 16
    k = 512 / (2 * half)
    w, h = 512, int(round((bottom - top) * k))
    x, y = np.meshgrid((np.arange(w) + 0.5) / k - half, (np.arange(h) + 0.5) / k + top)
    uv = subject.from_frame("front", np.stack([x + FRONT_X, y], -1))
    c = sample(raw.astype(float), uv[..., 0], uv[..., 1])
    # Inside the cheek line only: ears, outline and background stay out
    outline = np.load(OUT / "head_overlay.npz")["half_width"]
    outline = outline[outline[:, 1] > 90]
    outline = outline[outline[:, 1].argsort()]
    inside = np.interp(y, outline[:, 1], outline[:, 0]) - 7 - np.abs(x)
    # The drawn skin is shaded: a smooth sheet through its plain parts
    u, v = x / half, (y - top) / (bottom - top) * 2 - 1
    terms = np.stack([np.ones_like(u), u * u, v, v * v, u * u * v, u ** 4], -1)
    use = inside > 2
    for _ in range(12):
        fit = np.linalg.lstsq(terms[use][::7], c[use][::7], rcond=None)[0]
        local = terms @ fit
        off = np.abs(c - local).max(2)
        use = (inside > 2) & (off < max(6, np.percentile(off[inside > 2], 45)))
    away = np.abs(c - local).max(2)
    alpha = np.clip((away - 8) / 40, 0, 1)
    solid = np.maximum(alpha, 1e-3)[..., None]
    colour = np.clip(local + (c - local) / solid, 0, 255)
    edge = np.minimum(np.minimum(np.minimum(half - np.abs(x), y - top), bottom - y), inside)
    alpha = alpha * np.clip(edge / 9, 0, 1)
    out = np.dstack([colour, alpha * 255]).round().astype(np.uint8)
    out[out[..., 3] == 0] = 0
    return png(out), [0, (FLOOR - (top + bottom) / 2) * S], [2 * half * S, (bottom - top) * S]


# ------------------------------------------------------------------ all of it

def main():
    body = json.loads((OUT / "body.json").read_text("utf8"))
    bp = np.array(body["positions"]).reshape(-1, 3)
    neck = body["neck"]
    hp, quads, ring, back, ahead, r = head_with_neck(bp[neck])
    between = bridge(hp[ring], bp[neck], back, ahead)

    p = np.concatenate([bp, hp, *between])
    parts = np.array(["torso"] * len(bp) + ["head"] * len(hp) + ["neck"] * (N * len(between)), object)
    for f, part in zip(body["faces"], body["parts"]):
        for i in f:
            if parts[i] == "torso":
                parts[i] = part
    parts[np.unique([i for f, k in zip(body["faces"], body["parts"]) if k == "torso" for i in f])] = "torso"
    faces, regions = [list(f) for f in body["faces"]], list(body["regions"])
    faces += (quads + len(bp)).tolist()
    regions += ["skin"] * len(quads)
    levels = [[i + len(bp) for i in ring]]
    levels += [list(range(len(bp) + len(hp) + N * n, len(bp) + len(hp) + N * (n + 1))) for n in range(len(between))]
    for upper, lower in zip(levels, levels[1:] + [neck]):
        for i in range(N):
            j = (i + 1) % N
            faces.append([lower[i], lower[j], upper[j], upper[i]])
            regions.append("skin")
    p = np.round(p, 6)
    tris = triangles(faces)
    top, hits = checks.topology(tris), crossings(p, tris)
    gap = max(np.abs(p - q).sum(1).min() for q in p * (-1, 1, 1))
    volume = (p[tris[:, 0]] * np.cross(p[tris[:, 1]], p[tris[:, 2]])).sum() / 6
    ok = (not any(top[k] for k in ("open_edges", "crowded_edges", "inconsistent_edges", "pinched_vertices"))
          and top["parts"] == 1 and top["euler"] == 2 and not hits and gap < 3e-6 and volume > 0
          and r["ok"])
    print(f"\nwhole character {'PASS' if ok else 'FAIL'}  {len(tris)} tris, {len(between)} slices added in the neck")
    print("  ", top)
    print(f"   triangles through each other {len(hits)}  left/right difference {gap * 1000:.6f} mm  "
          f"volume {volume * 1000:.1f} litres  height {np.ptp(p[:, 1]):.3f} m")
    for x, y, z in hits[:8]:
        print(f"      at ({x / S:.0f}, {FLOOR - y / S:.0f}, {z / S + SIDE_Z:.0f})")

    (OUT / "report.json").write_text(json.dumps({
        "ok": bool(ok), "tris": len(tris), "points": len(p), "height": float(np.ptp(p[:, 1])),
        "crossings": [[round(float(v), 5) for v in q] for q in hits], "inward": int(r["geometry"]["inward_faces"]),
        "closed": not top["open_edges"] and top["parts"] == 1, "mirror_mm": round(float(gap) * 1000, 4),
        "outline_px": {f"{v} {k}": round(float(d.mean()), 2) for (v, k), (d, _) in r["outline"].items()},
        "pixel_mm": round(S * 1000, 3)}), "utf8")
    raw = np.load(OUT / "front.npy")
    look = lambda x, row, d=3: (lambda u, v: np.median(
        raw[v - d:v + d + 1, u - d:u + d + 1].reshape(-1, 3), 0))(
        *subject.from_frame("front", (FRONT_X + x, row)).astype(int))
    skin = look(0, front("brow_inner")[1] - 22)
    suit = look(0, (front("chest")[1] + front("waist")[1]) / 2)
    image, centre, size = face_image(raw, skin)
    (OUT / "face.png").write_bytes(image)
    face = f"{NAME}_face_{hashlib.md5(image).hexdigest()[:8]}"     # LowPoly Studio keeps a picture it has seen under its name
    project = {
        "format": "lowpoly-studio-project", "version": 1, "units": "meter", "upAxis": "Y",
        "settings": {"flatShading": False, "smoothAngle": 60, "mirrorX": True,
                     "characterHeight": DATA["height"], "palette": True},
        "regions": [{"id": "skin", "name": "Skin", "color": hex_color(skin), "tintable": True},
                    {"id": "suit", "name": "Underwear", "color": hex_color(suit), "tintable": False},
                    {"id": "hair", "name": "Hair", "color": "#5a3d2b", "tintable": True},
                    {"id": "cloth_primary", "name": "Cloth.Primary", "color": "#3d6bb0", "tintable": True},
                    {"id": "cloth_secondary", "name": "Cloth.Secondary", "color": "#c9a227", "tintable": True},
                    {"id": "leather", "name": "Leather", "color": "#6b4a2e", "tintable": False},
                    {"id": "metal", "name": "Metal", "color": "#9aa3ad", "tintable": False}],
        "objects": [{"id": 1, "name": "Body", "color": "#cccccc", "position": [0, 0, 0],
                     "rotation": [0, 0, 0], "scale": [1, 1, 1],
                     "mesh": {"positions": p.ravel().tolist(), "faces": faces, "regions": regions},
                     "skin": {"cuts": cuts(p, parts, body["shoulder_line"])},
                     "decal": {"image": face, "center": [round(v, 6) for v in centre],
                               "size": [round(v, 6) for v in size], "region": "skin"}}],
        "images": {face: "data:image/png;base64," + base64.b64encode(image).decode()}}
    path = OUT / f"{NAME}.lowpoly.json"
    path.write_text(json.dumps(project), "utf8")
    print(f"   {path.name} written")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
