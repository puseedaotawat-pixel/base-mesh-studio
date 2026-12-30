"""Keeps a finished smooth body as the base for the dressed characters in its style.

    python mesh_base.py --character <id>     after make_character.py; writes mesh_<style>.json

facet.py moves it onto the marks of a picture the way it moves a cage. Corners are in pixels of the
picture the body was made from: from the middle, row, forwards. Those of the arm are straightened:
distance from the shoulder's joint, above the arm's axis, forwards. Only the half with x >= 0 is kept.
"""
import json
import sys

import numpy as np

import assemble
import character
import subject
import smooth_face
import template
from facet import Marks
from subject import DATA, FLOOR, FRONT_X, NAME, OUT, SCALE as S, SIDE_Z


def ears(body):
    """The points of the head's right ear, and of its foot on the head: assemble.py lays the same head
    again, and tells their names."""
    halves, keep = [], template.lay_out

    def lay_out(*args, **more):
        out = keep(*args, **more)
        halves.append((out[3].leaning, out[3]))
        return out
    template.lay_out = lay_out
    p, *_ = assemble.head_with_neck(np.array(body["positions"]).reshape(-1, 3)[body["neck"]])
    for _, half in halves:
        names = half.names
        ear = [i for n, i in names.items() if n[0] in ("ear", "concha", "bowl")]
        foot = [names[template.NX, j, k] for j, k in template.EAR_CELLS]
        yield p, ear, foot


def main():
    m = Marks(DATA)
    model = json.loads((OUT / f"{NAME}.lowpoly.json").read_text("utf8"))["objects"][0]["mesh"]
    body = json.loads((OUT / "body.json").read_text("utf8"))
    p, faces = np.array(model["positions"]).reshape(-1, 3), model["faces"]
    parts = body["parts"] + ["head"] * (len(faces) - len(body["parts"]))
    first = len(body["positions"]) // 3
    head, ear, foot = min(ears(body), key=lambda q: np.abs(q[0] - p[first:first + len(q[0])]).max())
    miss = np.abs(head - p[first:first + len(head)]).max()
    if miss > 1e-4:
        sys.exit(f"the head was built otherwise (off by {miss * 1000:.1f} mm): run make_character.py {NAME} first")
    ear, foot = [first + i for i in ear], [first + i for i in foot]

    # Into the front picture's pixels
    front = subject.from_frame("front", np.stack([FRONT_X + p[:, 0] / S, FLOOR - p[:, 1] / S], 1))
    side = subject.from_frame("side", np.stack([SIDE_Z + p[:, 2] / S, FLOOR - p[:, 1] / S], 1))
    q = np.stack([front[:, 0] - m.zero, front[:, 1], (side[:, 0] - m.side_zero) * m.facing * m.k], 1)
    q[np.abs(q[:, 0]) < 1e-3, 0] = 0
    half = [i for i, f in enumerate(faces) if all(q[k, 0] >= 0 for k in f)]
    if 2 * len(half) != len(faces):
        sys.exit("faces cross the middle")

    # The armhole in the order of cage.py: front low, front, front top, top, back top, back, back low, armpit
    edges = {}
    for i in half:
        for a, b in zip(faces[i], faces[i][1:] + faces[i][:1]):
            edges.setdefault(frozenset((a, b)), set()).add(parts[i])
    beside = {}
    for a, b in (tuple(e) for e, of in edges.items() if of == {"arm", "torso"}):
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    ring = [next(iter(beside))]
    while len(ring) < len(beside):
        ring.append(next(k for k in beside[ring[-1]] if k not in ring[-2:]))
    turns = [r[i:] + r[:i] for r in (ring, ring[::-1]) for i in range(8)]
    hole = max(turns, key=lambda r: q[r[7], 1] - q[r[3], 1] + q[r[1], 2] - q[r[5], 2])

    # The arm hangs a little: straightened along a smooth line through its marks
    joints = [m.at(k) for k in ("shoulder", "elbow", "wrist", "fingertip")]
    along = np.concatenate([[0], np.cumsum([np.hypot(*(b - a)) for a, b in zip(joints, joints[1:])])])
    x, y = np.array(joints).T
    droop = np.polynomial.Polynomial.fit(x - x[0], y - y[0], 3)
    limb = sorted({k for i in half if parts[i] in ("arm", "hand") for k in faces[i]} - set(hole))
    rest = sorted({k for i in half for k in faces[i]} - set(limb) - set(hole))
    out = q[limb]
    d = out[:, 0] - x[0]
    out = np.stack([np.where(d > 0, np.interp(d, x - x[0], along) + np.maximum(d - (x[-1] - x[0]), 0), d),
                    y[0] + np.where(d > 0, droop(d), 0) - out[:, 1], out[:, 2]], 1)

    order = [*hole, *rest, *limb]
    index = {k: i for i, k in enumerate(order)}
    # Its marks in the same measures: forwards from 0, rows as in the front view, the arm level
    points = {k: {s: list(v) for s, v in slots.items()} for k, slots in DATA["points"].items()}
    for k, slots in points.items():
        if "side" in slots:
            slots["side"] = [m.ahead(k), m.crown + (slots["side"][1] - m.side_crown) * m.k]
    for k, d in zip(("elbow", "wrist", "fingertip"), along[1:]):
        points[k] = {"left": [m.zero - x[0] - d, y[0]], "right": [m.zero + x[0] + d, y[0]]}
    even = lambda v, n=2: np.round(np.asarray(v, float), n).tolist()
    file = character.HERE / f"mesh_{DATA['style']}.json"
    file.write_text(json.dumps(smooth_face.smooth({
        "from": NAME, "views": {"front": {"zero": m.zero}, "side": {"zero": 0.0, "facing": 1}},
        "points": {k: {s: even(v) for s, v in slots.items()} for k, slots in points.items()},
        "mesh": {"points": even(q[[*hole, *rest]], 3), "limb": even(out, 3), "faces": [[index[k] for k in faces[i]] for i in half],
                 "parts": [parts[i] for i in half], "regions": [model["regions"][i] for i in half],
                 "ear": sorted(index[i] for i in ear), "roots": sorted(index[i] for i in foot)}}, DATA["style"].startswith("chibi")),
        separators=(",", ":")), "utf8")
    print(f"{file.name}: {len(order)} corners, {len(half)} faces, {len(ear)} of them the ear's; {file.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
