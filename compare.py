"""A finished character beside the picture it was made from, at the same scale: what differs, by row.

    python compare.py --character <id> [--model <hair or outfit>] [--image <file>]
                      [--part x0 x1 row0 row1] [--view front|side|back] [--line x,row x,row ...]
                      [--out <picture>]

Run it before showing a model. Out comes out/<id>/compare.png, per view: the picture, the
model with its face, and the picture with the model's facets and outline drawn over it (creases that lie
beside the picture's light and shade are wrong, though the outline may fit). Printed: where
one colour of the model meets the next one, or the background, elsewhere than in the picture;
that is how hair that leaves too much of the face free shows up.
Pixels are the picture's: x from the figure's middle (side view: forwards), rows from the top.
--part looks closer at a piece of it, --line draws a line over all three.
The arms are turned down as in the picture. Hands and thin things always differ a little.
"""
import base64
import json
import sys

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen

from facet import Marks
from pose import arm_share, covered, hang, shoulder, triangles_of, worn_share
from subject import CHARACTER_DIR, DATA, NAME, OUT

LIGHT = np.array([0.25, 0.6, 0.76])
ALIKE = 0.02            # colours of the model closer than this (in hue) count as one
REACH = 12              # pixels round a border in which the picture's is looked for
CLEAR = 0.01            # how plainly the two colours must differ there
WORTH = 1.5             # pixels of difference worth telling
ROWS = 4                # over at least so many rows


def option(name, count=1):
    if name not in sys.argv:
        return None
    i = sys.argv.index(name) + 1
    if count == 0:
        got = []
        while i < len(sys.argv) and not sys.argv[i].startswith("--"):
            got.append(sys.argv[i])
            i += 1
        return got
    return sys.argv[i] if count == 1 else [float(v) for v in sys.argv[i:i + count]]


def pixels(image):
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    a = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
    return a[:, :image.width() * 3].reshape(image.height(), image.width(), 3).astype(float)


def picture_of(model):
    """The outfit's or the hair's own picture, else the bare body's."""
    for kind in ("wear", "hair"):
        found = sorted((CHARACTER_DIR / kind / model).glob("image.*")) if model else []
        if found:
            return found[0]
    return CHARACTER_DIR / DATA["views"]["front"]["image"]


def load(model, m, scale):
    """Corners (x, height, forwards) in picture pixels with the arms down, triangles, their colours."""
    data = json.loads((OUT / (f"{NAME}_{model}.lowpoly.json" if model else f"{NAME}.lowpoly.json")).read_text("utf8"))
    colours = {r["id"]: [int(r["color"][i:i + 2], 16) for i in (1, 3, 5)] for r in data["regions"]}
    marks, sole = [m.at(k) for k in ("shoulder", "elbow", "wrist")], m.row("sole")
    own = data["objects"][0]
    joint, level = shoulder(own, scale), np.array(own["mesh"]["positions"]).reshape(-1, 3) * scale
    skin = level, triangles_of(own["mesh"]["faces"]), arm_share(level, joint)
    points, tris, regions, at, cloth, cloth_tris = [], [], [], 0, [], []
    for o in data["objects"]:
        p, f = np.array(o["mesh"]["positions"]).reshape(-1, 3) * scale, triangles_of(o["mesh"]["faces"])
        t = skin[2] if o is own else np.zeros(len(p)) if o.get("bone") else worn_share(p, f, *skin)
        if o.get("worn"):
            cloth_tris.append(f)
            cloth.append(p)
        points.append(hang(p, t, joint, marks, sole))
        tris.append(f + at)
        regions += [r for f, r in zip(o["mesh"]["faces"], o["mesh"]["regions"]) for _ in range(len(f) - 2)]
        at += len(p)
    tris, regions = np.concatenate(tris), np.array(regions)
    if cloth:
        seen = np.ones(len(tris), bool)
        polygons = own["mesh"]["faces"]
        hidden = np.any([covered(level, polygons, q, f) for q, f in zip(cloth, cloth_tris)], 0)
        seen[:len(skin[1])] = ~np.repeat(hidden, [len(f) - 2 for f in polygons])
        tris, regions = tris[seen], regions[seen]
    return np.concatenate(points), tris, regions, colours, look(data, scale)


def look(data, scale):
    """What the body's skin looks like close to: the face's picture (colours, cover, left, top and
    size in pixels) and the angle up to which facets shade as one."""
    d, s = data["objects"][0].get("decal"), data["settings"]
    if not d:
        return None, 0 if s["flatShading"] else s["smoothAngle"]
    image = QImage()
    image.loadFromData(base64.b64decode(data["images"][d["image"]].split(",")[1]))
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    a = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4).astype(float)
    (x, y), (w, h) = d["center"], d["size"]
    return (a, (x - w / 2) * scale, (y + h / 2) * scale, w * scale, h * scale, d["region"]), 0 if s["flatShading"] else s["smoothAngle"]


def lit_corners(p, tris, n, angle):
    """Normals per corner of every triangle: the mean of the facets round it that turn less than the angle."""
    out, limit = np.repeat(n[:, None], 3, 1), np.cos(np.radians(angle))
    if not angle:
        return out
    area = np.linalg.norm(np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]]), axis=1)
    order = np.argsort(tris.ravel(), kind="stable")
    for corners in np.split(order, np.nonzero(np.diff(tris.ravel()[order]))[0] + 1):
        t = corners // 3
        alike = n[t] @ n[t].T > limit
        s = (alike * area[t]) @ n[t]
        out[t, corners % 3] = s / np.maximum(np.linalg.norm(s, axis=1), 1e-9)[:, None]
    return out


def turned(p, view):
    x, y, z = p.T
    return np.stack({"front": (x, y, z), "side": (z, y, -x), "back": (-x, y, -z)}[view], 1)


def draw(q, tris, box, sole, k):
    """The nearest triangle of every pixel (-1: none)."""
    x0, x1, r0, r1 = box
    w, h = int((x1 - x0) * k), int((r1 - r0) * k)
    s = np.stack([(q[:, 0] - x0) * k, (sole - q[:, 1] - r0) * k, q[:, 2]], 1)
    near, own = np.full((h, w), -1e9), np.full((h, w), -1)
    for i, (a, b, c) in enumerate(s[tris]):
        lo = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)[:2]).astype(int), 0)
        hi = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)[:2]).astype(int) + 1, (w, h))
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if (hi <= lo).any() or abs(d) < 1e-9:
            continue
        y, x = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]] + 0.5
        u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / d
        v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / d
        z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
        part = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
        on = (u >= 0) & (v >= 0) & (u + v <= 1) & (z > near[part])
        near[part][on], own[part][on] = z[on], i
    return own


def shares(q, tris, own, box, sole, k):
    """Where every pixel lies in its triangle: the shares of the three corners."""
    y, x = np.mgrid[0:own.shape[0], 0:own.shape[1]] + 0.5
    x, y = x / k + box[0], sole - y / k - box[2]
    a, b, c = (q[tris[own][..., i], :2] for i in range(3))
    d = (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (c[..., 0] - a[..., 0]) * (b[..., 1] - a[..., 1])
    d = np.where(np.abs(d) < 1e-9, 1, d)
    u = ((x - a[..., 0]) * (c[..., 1] - a[..., 1]) - (c[..., 0] - a[..., 0]) * (y - a[..., 1])) / d
    v = ((b[..., 0] - a[..., 0]) * (y - a[..., 1]) - (x - a[..., 0]) * (b[..., 1] - a[..., 1])) / d
    return np.stack([1 - u - v, u, v], -1), x, y


def hue(c):
    c = np.asarray(c, float)
    return c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1)


def groups(regions, colours):
    """{region: the name of its colour}: colours nearly alike cannot be told apart in the picture."""
    kept, out = [], {}
    for r in dict.fromkeys(regions):
        same = next((n for n in kept if np.linalg.norm(hue(colours[n]) - hue(colours[r])) < ALIKE), None)
        out[r] = same or r
        if not same:
            kept.append(r)
    return out


def likeness(a, figure, kind, names, ground):
    """{colour: how unlike it every pixel of the picture is}. What a colour looks like in light
    and in shade is learnt where the model has it, well inside; -1 is the background."""
    inside = kind.copy()
    for n in (3, -3):
        for axis in (0, 1):
            inside[np.roll(kind, n, axis) != kind] = -2
    feature = lambda c: np.concatenate([hue(c) * 3, np.asarray(c, float).mean(-1, keepdims=True) / 255], -1)
    seen, out = feature(a), {}
    for i in range(-1, len(names)):
        if i < 0:
            centres = [ground]
        else:
            c = a[(inside == i) & figure]
            if len(c) < 60:
                continue
            centres = [np.median(part, 0) for part in np.array_split(c[np.argsort(c.sum(1))], 6)]
        out[i] = np.min([((seen - feature(np.array(c))) ** 2).sum(-1) for c in centres], 0)
    return out


def borders(kind, unlike, box, k):
    """Every place where the model changes colour along a row, and where the picture does so
    nearby: {(left colour, right colour): [(row, x in the model, x in the picture)]}."""
    out, reach = {}, REACH * k
    for r in range(kind.shape[0] // k):
        y = r * k + k // 2
        line = kind[y]
        cut = np.concatenate([[0], np.nonzero(np.diff(line))[0] + 1, [len(line)]])
        for before, at, after in zip(cut, cut[1:], cut[2:]):
            i, j = line[at - 1], line[at]
            if min(at - before, after - at) < 3 * k or i not in unlike or j not in unlike:
                continue
            lo, hi = max(at - reach, 0), min(at + reach, len(line))
            gain = unlike[j][y, lo:hi] - unlike[i][y, lo:hi]        # above 0: more like the left colour
            total = np.concatenate([[0], np.cumsum(gain)])
            s = int(total.argmax())
            # Both colours have to be there, on their own sides
            if min(s, hi - lo - s) < 2 * k or gain[max(s - 3 * k, 0):s].mean() < CLEAR or gain[s:s + 3 * k].mean() > -CLEAR:
                continue
            out.setdefault((i, j), []).append((box[2] + r, box[0] + at / k, box[0] + (lo + s) / k))
    return out


def differences(found, names):
    """[(weight, text)]: runs of rows where a border lies elsewhere than in the picture."""
    out, label = [], lambda i: "background" if i < 0 else names[i]
    for (i, j), places in found.items():
        chains = []
        for p in places:                    # by rows: each goes on from the nearest one above it
            near = [c for c in chains if 0 < p[0] - c[-1][0] <= 2 and abs(p[1] - c[-1][1]) <= 4]
            if near:
                min(near, key=lambda c: abs(p[1] - c[-1][1])).append(p)
            else:
                chains.append([p])
        for c in chains:
            c = np.array(c)
            d = c[:, 1] - c[:, 2]
            d = np.array([np.median(d[max(n - 2, 0):n + 3]) for n in range(len(d))])
            for sign in (1, -1):
                on = np.concatenate([[0], (d * sign > WORTH).astype(int), [0]])
                for a, b in zip(np.nonzero(np.diff(on) == 1)[0], np.nonzero(np.diff(on) == -1)[0]):
                    if b - a >= ROWS:
                        mean, x = np.abs(d[a:b]).mean(), c[a:b].mean(0)
                        out.append((mean * (b - a), f"{label(i)} | {label(j)}, rows {c[a, 0]:.0f}-{c[b - 1, 0]:.0f}: "
                                    f"at x {x[1]:.1f}, in the picture {x[2]:.1f} ({mean:.1f} px too far {'right' if sign > 0 else 'left'})"))
    return [text for _, text in sorted(out, reverse=True)]


def main():
    m, model = Marks(DATA), option("--model") or ""
    file = option("--image") or picture_of(model)
    sheet = QImage(str(file))
    if sheet.isNull():
        sys.exit(f"cannot open {file}")
    own_sheet = QImage(str(CHARACTER_DIR / DATA["views"]["front"]["image"]))
    if sheet.size() != own_sheet.size():
        sys.exit(f"{file} is not drawn in the frame of the character's own picture: sizes differ")
    whole = pixels(sheet)
    ground = np.median(whole[:4].reshape(-1, 3), 0)
    sole, scale = m.row("sole"), (m.row("sole") - m.crown) / DATA["height"]
    p, tris, regions, colours, (face, angle) = load(model, m, scale)
    same = groups(regions, colours)
    names = list(dict.fromkeys(same.values()))
    index = np.array([names.index(same[r]) for r in regions])
    names = ["/".join(r for r in same if same[r] == n) for n in names]
    # Where each view stands in the sheet; the back view is the third figure, if there is one
    middle = {"front": m.zero, "side": m.side_zero}
    busy = np.abs(whole - ground).max(2)[int(m.crown):int(sole)].max(0) > 45
    starts, ends = np.nonzero(np.diff(busy.astype(int)) == 1)[0] + 1, np.nonzero(np.diff(busy.astype(int)) == -1)[0] + 1
    # (character.json may name its middle: "back": {"zero": <column>})
    behind = [(a, b) for a, b in zip(starts, ends) if b - a > 60 and a > m.side_zero]
    if "zero" in m.data["views"].get("back", {}):
        middle["back"] = m.data["views"]["back"]["zero"]
    elif behind:
        a, b = behind[0]
        head = np.nonzero((np.abs(whole - ground).max(2) > 45)[int(m.row("neck")), a:b])[0]
        middle["back"] = a + (head[0] + head[-1] + 1) / 2
    views, part = [option("--view")] if option("--view") else list(middle), option("--part", 4)
    line = [tuple(map(float, v.split(","))) for v in option("--line", 0) or []]
    light, rows = LIGHT / np.linalg.norm(LIGHT), []
    print(f"{NAME} {model or 'bare'} against {file}")
    for view in views:
        if view not in middle or m.facing != 1 or abs(m.k - 1) > 0.02:
            print(f"   {view}: not at the front view's scale in this picture, skipped")
            continue
        q = turned(p, view)
        reach = 1.08 * np.abs(q[:, 0]).max()
        box = [int(v) for v in part] if part else [int(-reach) - 6, int(reach) + 6, int(sole - q[:, 1].max()) - 8, int(sole) + 6]
        k = max(2, min(12, 900 // (box[1] - box[0]), 1000 // (box[3] - box[2])))
        own = draw(q, tris, box, sole, k)
        a = pixels(sheet.copy(QRect(round(middle[view] + box[0]), box[2], box[1] - box[0], box[3] - box[2])).scaled(
            own.shape[1], own.shape[0], Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation))
        figure, kind = np.abs(a - ground).max(2) > 28, np.where(own >= 0, index[own], -1)
        places = borders(kind, likeness(a, figure, kind, names, ground), box, k)
        found, on = differences(places, names), own >= 0
        print(f"   {view}: outline overlap {(on & figure).sum() / max((on | figure).sum(), 1):.3f}; "
              f"{sum(map(len, places.values()))} places where the colour changes, {len(found)} stretches differ")
        for text in found[:20]:
            print("      " + text)
        n = np.cross(q[tris[:, 1]] - q[tris[:, 0]], q[tris[:, 2]] - q[tris[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
        # As the Studio draws it: smooth where facets hardly turn, the face's picture on the skin in front
        inside, x, y = shares(q, tris, own, box, sole, k)
        shade = (lit_corners(q, tris, n, angle)[own] * inside[..., None]).sum(2) @ light
        base = np.array([colours[r] for r in regions], float)[own]
        if face and view == "front":
            a4, left, top, w, h, region = face
            i, j = ((top - y) / h * len(a4)).astype(int), ((x - left) / w * a4.shape[1]).astype(int)
            here = on & (regions[own] == region) & (n[own][..., 2] > 0.2) & (i >= 0) & (j >= 0) & (i < len(a4)) & (j < a4.shape[1])
            c = a4[i[here], j[here]]
            base[here] += (c[:, :3] - base[here]) * c[:, 3:] / 255
        ours = np.where(on[..., None], np.clip(base * (0.55 + 0.45 * np.clip(shade, -0.6, 1))[..., None], 0, 255), ground)
        edge = np.zeros(own.shape, bool)
        for axis in (0, 1):
            other = np.roll(own, 1, axis)
            bent = (n[own] * n[other]).sum(-1) < 0.995
            edge |= (other != own) & (bent | (other < 0) | (own < 0) | (kind != np.roll(kind, 1, axis)))
        over = a.copy()
        over[edge] = (30, 90, 255)
        panel = np.concatenate([a, ours, over], 1).clip(0, 255).astype(np.uint8).copy()
        image = QImage(panel.data, panel.shape[1], panel.shape[0], panel.shape[1] * 3, QImage.Format.Format_RGB888).copy()
        if line:
            brush = QPainter(image)
            brush.setPen(QPen(QColor(255, 225, 0), 3))
            for j in range(3):
                for (x, y), (x2, y2) in zip(line, line[1:]):
                    brush.drawLine(*(int(v) for v in ((x - box[0]) * k + j * own.shape[1], (y - box[2]) * k,
                                                       (x2 - box[0]) * k + j * own.shape[1], (y2 - box[2]) * k)))
            brush.end()
        rows.append(image)
    if not rows:
        return 1
    canvas = QImage(max(i.width() for i in rows), sum(i.height() for i in rows), QImage.Format.Format_RGB888)
    canvas.fill(QColor(*(int(v) for v in ground)))
    brush, y = QPainter(canvas), 0
    for i in rows:
        brush.drawImage(0, y, i)
        y += i.height()
    brush.end()
    path = option("--out") or str(OUT / "compare.png")
    canvas.save(path)
    print(f"   {path}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    sys.exit(main())
