"""Pictures of a smooth character beside its photograph (the photograph above, the model below):

python real_shot.py <id>  -> out/<id>/compare_body.png, compare_head.png
python real_shot.py <id> <picture.png> <height> <light 0..1> "<eye>,<left>,<top>,<right>,<bottom>" ... [--bald]

One picture beside the other. eye: front, side, back or degrees (-90 = side; "40^20" also looks down by 20);
left and right in picture pixels from the middle, top and bottom in rows; a leading p cuts that box from the photograph.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

import real
from real_hair import hair_mesh
from real_views import OUT, PHOTO, look_up, shape

WALL = np.float32((72, 92, 102))
TURN = {"front": 0, "side": -90, "back": 180}
FINER = 2                                                             # drawn larger, then averaged


@lru_cache
def thing(name):
    """(points, triangles, texture places, normals, picture with alpha) of "skin" or "hair"."""
    from PySide6.QtGui import QImage
    d = hair_mesh() if name == "hair" else np.load(OUT / "fine_low.npz")
    i = QImage(str(OUT / f"{name}.png")).convertToFormat(QImage.Format.Format_RGBA8888)
    tex = np.frombuffer(i.constBits(), np.uint8).reshape(i.height(), i.width(), 4).astype(np.float32)
    p, t = d["p"].astype(float), d["t"]
    return p, t, d["uv"], real.vertex_normals(p, t), tex


def model(names, eye, box, high, light):
    eye, up = (*eye.split("^"), 0)[:2]
    a, e = np.radians(float(TURN.get(eye, eye))), np.radians(float(up))
    right, ahead, over = np.array([np.cos(a), 0, -np.sin(a)]), np.array([np.sin(a), 0, np.cos(a)]), np.array([0, 1.0, 0])
    ahead, over = ahead * np.cos(e) + over * np.sin(e), over * np.cos(e) - ahead * np.sin(e)
    lamp = (right * -0.5 + over * 0.5 + ahead * 0.7) / 0.995
    left, top, r, bottom = box
    k = high * FINER / (bottom - top)
    size = high * FINER, int((r - left) * high / (bottom - top)) * FINER
    middle = np.array([0, shape.FLOOR - (top + bottom) / 2, 0])
    img, deep, which = np.tile(WALL, (*size, 1)), np.full(size, -np.inf), np.full(size, -1)
    for name in names:
        p, t, uv, normals, tex = thing(name)
        q = p - middle
        xy = np.stack([(q @ right - left) * k, size[0] / 2 - (q @ over) * k], 1)

        def colour(i, b):
            u = (uv[i] * b[..., None]).sum(1)
            return look_up(tex, np.stack([u[:, 0], 1 - u[:, 1]], 1) * len(tex))

        def paint(i, b, y, x):
            n = (normals[t[i]] * b[..., None]).sum(1)
            if name == "hair":                                            # strips are seen from both sides
                n *= np.where(n @ ahead < 0, -1, 1)[:, None]
            img[y, x] = colour(i, b)[:, :3] * (1 - light + light * 1.35 * np.clip(n @ lamp, 0, 1))[:, None]
        real.raster(xy, q @ ahead, t, deep, which, paint, (lambda i, b: colour(i, b)[:, 3] > 127) if name == "hair" else None)
    return img.reshape(high, FINER, -1, FINER, 3).mean((1, 3))


def photograph(eye, box, high):
    left, top, r, bottom = box
    a, k = real.load_image(PHOTO).astype(np.float32), high / (bottom - top)
    y, x = np.mgrid[0:high, 0:int((r - left) * k)]
    at = np.stack([shape.MIDDLE[eye] + left + (x.ravel() + 0.5) / k, top + (y.ravel() + 0.5) / k], 1)
    out = look_up(a, at).reshape(*y.shape, 3)
    out[(at[:, 0] < 0).reshape(y.shape) | (at[:, 0] > a.shape[1]).reshape(y.shape)] = WALL
    return out


def panel(job):
    names, eye, box, high, light = job
    return photograph(eye[1:], box, high) if eye[0] == "p" else model(names, eye, box, high, light)


def main():
    args = [a for a in sys.argv[2:] if a != "--bald"]
    names = ["skin"] if "--bald" in sys.argv else ["skin", "hair"]
    with ProcessPoolExecutor(3) as pool:
        if args:
            boxes = [a.split(",") for a in args[3:]]
            jobs = [(names, b[0], tuple(map(float, b[1:])), int(args[1]), float(args[2])) for b in boxes]
            sheets = {args[0]: [list(pool.map(panel, jobs))]}
        else:
            h, w, _ = real.load_image(PHOTO).shape
            cut = [0, *((a + b) // 2 for a, b in shape.CLEAR[1:-1]), w]             # the walls between the three figures
            body = {v: (cut[i] - shape.MIDDLE[v], 0, cut[i + 1] - shape.MIDDLE[v], h) for i, v in enumerate(shape.MIDDLE)}
            jobs = [(names, p + v, b, high, light) for boxes, high, light in ((body, h, 0.12), (shape.HEAD_BOX, 620, 0.15)) for p in ("p", "") for v, b in boxes.items()]
            done = list(pool.map(panel, jobs))
            sheets = {OUT / "compare_body.png": [done[:3], done[3:6]], OUT / "compare_head.png": [done[6:9], done[9:]]}
    for path, rows in sheets.items():
        real.save_png(path, np.concatenate([np.concatenate(r, 1) for r in rows]).clip(0, 255).astype(np.uint8))
        print(path)


if __name__ == "__main__":
    main()
