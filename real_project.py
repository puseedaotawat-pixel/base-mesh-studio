"""The LowPoly Studio project of a smooth character: python real_project.py <id> -> out/<id>/<id>.lowpoly.json

The skin is sculpted and painted with the arms as in the picture; LowPoly Studio wants them level.
level() finds the level place of every point that its bending brings back to where the picture has it.
"""
import base64
import hashlib
import json

import numpy as np

import real
from real_hair import hair_mesh
from real_views import NAME, OUT, shape

F = shape.FLOOR
K = shape.HEIGHT / (F - shape.CROWN)
ARM = dict(row=shape.SHOULDER[1], thick=np.array(shape.THICK[:2]), deep=np.zeros(2))         # what LowPoly Studio finds at shoulder and elbow: see measure()


def joints():
    """Shoulder, elbow, wrist in the picture and level; the turns of the upper arm and forearm."""
    s, e, w = (np.array([x, F - r]) for x, r in ((shape.SHOULDER[0], ARM["row"]), shape.ELBOW, shape.WRIST))
    l1, l2 = np.linalg.norm(e - s), np.linalg.norm(w - e)
    turn = lambda v: np.array([[v[0], -v[1]], [v[1], v[0]]]) / np.linalg.norm(v)
    return (s, e, w), (s, s + (l1, 0), s + (l1 + l2, 0)), (turn(e - s), turn(w - e))


def shares(q, z, flat):
    """How much a level point follows the upper arm, and the forearm (LowPoly Studio, scene/skin.ts)."""
    out = []
    for j, r, m in zip(flat[:2], ARM["thick"], ARM["deep"]):
        along, off = q[:, 0] - j[0], np.hypot(q[:, 1] - j[1], z - m)
        t = np.clip((along + r / 2) / r, 0, 1)
        out.append(np.where(off < 1.6 * r, t * t * (3 - 2 * t), along > 0) * (np.abs(q[:, 1] - j[1]) < 80))
    return out


def bend(q, z):
    """Level -> as in the picture (x >= 0)."""
    there, flat, (a, b) = joints()
    s, e = shares(q, z, flat)
    s, e = s[:, None], e[:, None]
    arm = (1 - e) * ((q - flat[0]) @ a.T + there[0]) + e * ((q - flat[1]) @ b.T + there[1])
    return (1 - s) * q + s * arm, s, e


def measure(q, t):
    """The joints' middles and the limb's radius there, worked out from the level mesh as LowPoly Studio does (scene/bodySplit.ts, skin.ts)."""
    _, flat, _ = joints()
    e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    a, b = q[e[:, 0]], q[e[:, 1]]
    near = np.abs(q[:, 1] - flat[0][1]) < 60
    rows, deep, thick = [], [], []
    for k, (j, r) in enumerate(zip(flat[:2], ARM["thick"])):
        cut = (a[:, 0] - j[0]) * (b[:, 0] - j[0]) < 0
        u = ((j[0] - a[cut, 0]) / (b[cut, 0] - a[cut, 0]))[:, None]
        ring = a[cut] * (1 - u) + b[cut] * u
        ring = ring[(ring[:, 1] < j[1] + 1.7 * r) & (ring[:, 1] > j[1] - 1.9 * r)]
        mid = (ring.min(0) + ring.max(0)) / 2
        own = q[near & (q[:, 0] > j[0]) & (q[:, 0] < flat[k + 1][0])]
        long = 2 * np.linalg.norm(own.mean(0) - mid)
        own = np.sort(np.linalg.norm(own[own[:, 0] - j[0] < 0.3 * long][:, 1:] - mid[1:], axis=1))
        rows.append(F - mid[1]), deep.append(mid[2]), thick.append(own[int(len(own) * 0.6)])
    return dict(row=rows[0], thick=np.array(thick), deep=np.array(deep))


def level(p, t):
    """The level points; the joints' places depend on them, so both are found in turns."""
    for _ in range(6):
        q = straighten(p)
        new = measure(q, t)
        off = abs(new["row"] - ARM["row"]) + np.abs(new["deep"] - ARM["deep"]).max()
        ARM.update(new)
        if off < 0.05:
            break
    print(f"shoulder at row {ARM['row']:.1f} (last change {off:.2f} px), limbs", ARM["thick"].round(1))
    return straighten(p)


def straighten(p):
    there, flat, (a, b) = joints()
    side, goal, z = np.where(p[:, 0] < 0, -1, 1), np.stack([np.abs(p[:, 0]), p[:, 1]], 1), p[:, 2]
    limb = shape.is_limb(p)
    past = (goal - there[1]) @ (a[:, 0] + b[:, 0]) > 0
    q = np.where(limb[:, None], np.where(past[:, None], (goal - there[1]) @ b + flat[1], (goal - there[0]) @ a + flat[0]), goal)
    for _ in range(60):
        now, s, e = bend(q, z)
        miss = goal - now
        q = q + 0.6 * ((1 - s) * miss + s * ((1 - e) * (miss @ a) + e * (miss @ b)))
    miss = np.linalg.norm(goal - bend(q, z)[0], axis=1)
    print(f"level: off by {np.percentile(miss, 99):.2f} px at worst for 99 %, {miss.max():.1f} px at most")
    return np.stack([side * q[:, 0], q[:, 1], z], 1)


def cuts(p):
    """The joints' lines in the front view, metres; the child part lies left of each."""
    _, flat, _ = joints()
    line = lambda pts: [[round(x * K, 6), round(y * K, 6)] for x, y in pts]
    upright = lambda j, r: ((j[0], j[1] + 1.7 * r), (j[0], j[1] - 1.9 * r))
    top = F - shape.CROTCH_ROW - 3
    out = [dict(joint="Neck", name="Head", parent="Hips", optional=True, points=line(((-34, F - shape.NECK_ROW), (34, F - shape.NECK_ROW))))]
    level_ = lambda row: ((92, F - row), (0.3, F - row))
    for joint, name, parent, pts in (
            ("Shoulder", "UpperArm", "Hips", upright(flat[0], ARM["thick"][0])), ("Elbow", "Forearm", "UpperArm", upright(flat[1], 18)),
            ("Wrist", "Hand", "Forearm", upright(flat[2], 18)), ("Hip", "Thigh", "Hips", ((92, top + 46), (0, top), (0, -10))),
            ("Knee", "Shin", "Thigh", level_(shape.KNEE_ROW)), ("Ankle", "Foot", "Shin", level_(shape.ANKLE_ROW))):
        for s in "LR":
            v = pts if s == "L" else [(-x, y) for x, y in reversed(pts)]
            out.append(dict(joint=f"{joint}.{s}", name=f"{name}.{s}", parent=parent if parent == "Hips" else f"{parent}.{s}", points=line(v)))
    return out + [dict(joint="Waist", name="Chest", parent="Hips", points=line(((-72, F - shape.WAIST_ROW), (72, F - shape.WAIST_ROW))))]


def picture(name):
    data = (OUT / f"{name}.png").read_bytes()
    size = int.from_bytes(data[16:20], "big")
    return f"{NAME}_{name}_{hashlib.md5(data).hexdigest()[:8]}", "data:image/png;base64," + base64.b64encode(data).decode(), size


def whole_picture(p, t, uv, at):
    """LowPoly Studio exports only the texels that a face covers and leaves black between the pieces, and from
    afar that black shows as dark seams (mipmaps). A tiny closed body hidden inside the figure, whose faces
    cover the whole picture, keeps all of it."""
    corners = at + 1.5 * np.array([(-1, -1, 0), (1, -1, 0.5), (1, 1, 0), (-1, 1, 0.5)])
    faces = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)])
    square = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    return np.concatenate([p, corners]), np.concatenate([t, len(p) + faces]), np.concatenate([uv, square[faces]])


def thing(number, name, p, t, uv, regions, image, size, cutout=False, **more):
    mesh = {"positions": np.round(p, 6).ravel().tolist(), "faces": t.tolist()}
    return {"id": number, "name": name, "color": "#cccccc", "position": [0, 0, 0], "rotation": [0, 0, 0], "scale": [1, 1, 1],
            "mesh": {**mesh, "regions": regions}, **more,
            "paint": {"image": image, "size": size, **({"cutout": True} if cutout else {}), "layout": {**mesh, "uvs": np.round(uv.reshape(len(t), 6), 6).tolist()}}}


def main():
    a, b = np.load(OUT / "fine_low.npz"), hair_mesh()
    p, t = a["p"].astype(float), a["t"]
    q = level(p, t)
    c = p[t].mean(1)
    tex = real.load_image(OUT / "skin.png")
    u = a["uv"].mean(1)
    colour = tex[np.clip(((1 - u[:, 1]) * len(tex)).astype(int), 0, len(tex) - 1), np.clip((u[:, 0] * len(tex)).astype(int), 0, len(tex) - 1)].astype(int)
    row, limb = F - c[:, 1], shape.is_limb(c)
    white = colour[:, 0] - colour[:, 2] < 34
    region = np.where(row > 694, "leather", np.where(~limb & ((row > 338) | (white & (row > 158) & (row < 282))), "cloth_primary", "skin"))
    regions = [{"id": i, "name": n, "color": h, "tintable": False} for i, n, h in (
        ("skin", "Skin", "#d9a88a"), ("cloth_primary", "Cloth.Primary", "#d4d5d3"), ("leather", "Leather", "#c9c4b4"), ("hair", "Hair", "#c0a294"))]
    chest = p[(np.abs(p[:, 0]) < 8) & (np.abs(F - p[:, 1] - 215) < 8), 2]
    body, faces, uv = whole_picture(q, t, a["uv"], (0, F - 215, (chest.min() + chest.max()) / 2))
    region = np.concatenate([region, ["cloth_primary"] * (len(faces) - len(t))])
    wig = whole_picture(b["p"].astype(float), b["t"], b["uv"], (0, F - 95, 0))
    skin, skin_data, size = picture("skin")
    hair, hair_data, hair_size = picture("hair")
    project = {"format": "lowpoly-studio-project", "version": 1, "units": "meter", "upAxis": "Y",
               "settings": {"flatShading": False, "smoothAngle": 75, "mirrorX": False, "characterHeight": shape.HEIGHT, "palette": True},
               "regions": regions,
               "objects": [thing(1, "Body", body * K, faces, uv, region.tolist(), skin, size, skin={"cuts": cuts(q)}),
                           thing(2, "Hair_01_fixed", wig[0] * K, wig[1], wig[2], ["hair"] * len(wig[1]), hair, hair_size, cutout=True, bone="Head", category="Hair")],
               "images": {skin: skin_data, hair: hair_data}}
    path = OUT / f"{NAME}.lowpoly.json"
    path.write_text(json.dumps(project), "utf8")
    # closed skin?
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    _, n = np.unique(e, axis=0, return_counts=True)
    print("body", len(faces), "hair", len(wig[1]), "edges not shared by two:", int((n != 2).sum()), f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
