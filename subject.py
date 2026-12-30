"""The character being sculpted, in one common frame.

Pick it with `--character <id>` (default chibi_girl). Every picture is moved,
scaled and if needed mirrored so that the head is the same size in the same
place: crown at row 75, chin at row 299, front view centred on column 303.5,
side view facing right round column 668. All "pixels" in the head scripts are
pixels of this frame. For chibi_girl it is the picture itself.

characters/<id>/head.json (optional) holds what the marks cannot tell, in the
picture's own pixels; see `extra`.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

import character

HERE = Path(__file__).parent
CROWN, CHIN, FRONT_X, SIDE_MIDDLE = 75, 299, 303.5, 668
FRAME = (330, 860)       # rows, columns kept when a picture has to be resampled


def _chosen():
    if "--character" in sys.argv:
        return sys.argv[sys.argv.index("--character") + 1]
    return os.environ.get("SCULPT_CHARACTER", "chibi_girl")


NAME = _chosen()
OUT = character.HOME / "out" / NAME
OUT.mkdir(parents=True, exist_ok=True)
DATA = character.load(NAME)
CHARACTER_DIR = character.CHARACTERS / NAME
_file = CHARACTER_DIR / "head.json"
EXTRA = json.loads(_file.read_text("utf8")) if _file.exists() else {}

_crown, _sole = character.span(DATA, "front")
_side = character.span(DATA, "side")
_v = DATA["views"]
_k = (CHIN - CROWN) / (DATA["points"]["chin"]["middle"][1] - _crown)
_ks = _k * (_sole - _crown) / (_side[1] - _side[0])
_mid = (_v["side"]["measure"]["left"] + _v["side"]["measure"]["right"]) / 2
_facing = _v["side"].get("facing", 1)


def to_frame(view, p):
    """The picture's pixels -> the common frame."""
    p = np.asarray(p, float)
    if view == "front":
        return np.stack([FRONT_X + (p[..., 0] - _v["front"]["zero"]) * _k,
                         CROWN + (p[..., 1] - _crown) * _k], -1)
    return np.stack([SIDE_MIDDLE + (p[..., 0] - _mid) * _facing * _ks,
                     CROWN + (p[..., 1] - _side[0]) * _ks], -1)


def from_frame(view, p):
    p = np.asarray(p, float)
    if view == "front":
        return np.stack([(p[..., 0] - FRONT_X) / _k + _v["front"]["zero"],
                         (p[..., 1] - CROWN) / _k + _crown], -1)
    return np.stack([(p[..., 0] - SIDE_MIDDLE) / (_facing * _ks) + _mid,
                     (p[..., 1] - CROWN) / _ks + _side[0]], -1)


FLOOR = float(to_frame("front", (0, _sole))[1])             # row of the soles, y = 0
SIDE_Z = float(to_frame("side", (_v["side"]["zero"], 0))[0])  # column where z = 0
SCALE = DATA["height"] / (FLOOR - CROWN)                    # metres per pixel
RESAMPLED = _k != 1 or _facing != 1

MARKS = {key: {slot: to_frame("side" if slot == "side" else "front", xy) for slot, xy in p.items()}
         for key, p in DATA["points"].items()}


def front(key):
    """A mark in the front view, folded onto one half: (offset from the middle, row)."""
    p = MARKS[key]
    if "middle" in p:
        return np.array([0.0, p["middle"][1]])
    return np.array([(p["right"][0] - p["left"][0]) / 2, (p["left"][1] + p["right"][1]) / 2])


def side(key):
    return MARKS[key]["side"]


def extra(name, default=None):
    """A value of head.json, or the default worked out from the marks."""
    return EXTRA.get(name, default)


def picture():
    """The picture in the common frame (made by read_image.py: out/<id>/<view>.npy)."""
    raw = {v: np.load(OUT / f"{v}.npy") for v in ("front", "side")}
    if not RESAMPLED:
        return raw["front"]
    h, w = FRAME
    out = np.empty((h, w, 3), np.uint8)
    split = 500          # the front view's columns end here, the side view's begin
    y, x = np.mgrid[0:h, 0:w] + 0.5
    for view, part in (("front", slice(0, split)), ("side", slice(split, w))):
        a = raw[view].astype(float)
        q = from_frame(view, np.stack([x[:, part], y[:, part]], -1)) - 0.5
        # Outside the picture: its corner's background
        gone = (q < 0).any(-1) | (q[..., 0] > a.shape[1] - 1) | (q[..., 1] > a.shape[0] - 1)
        q = np.clip(q, 0, (a.shape[1] - 1.001, a.shape[0] - 1.001))
        i = q.astype(int)
        t = (q - i)
        at = lambda dx, dy: a[i[..., 1] + dy, i[..., 0] + dx]
        tx, ty = t[..., :1], t[..., 1:]
        v = (at(0, 0) * (1 - tx) + at(1, 0) * tx) * (1 - ty) + (at(0, 1) * (1 - tx) + at(1, 1) * tx) * ty
        v[gone] = np.median(a[:4].reshape(-1, 3), 0)
        out[:, part] = v.round()
    # The front view's arms or a neighbouring figure must not reach into the side view
    return out
