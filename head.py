"""Stage 3: sculpt the features onto the stage 2 skull.

    python make_head.py <id>
"""
import json
import sys

import numpy as np

import outline
import sdf
from build import examine, report
from fit import least_squares, silhouette_distance
from mesher import mesh_sdf, write_obj
from outline import NOSE_COLUMN
from subject import FLOOR, OUT, SCALE as S, SIDE_Z, extra, front, picture, side
from skull import compare, mask_edge, mesh_mask, asymmetry, skull

# Relief, pixels of the common frame. The drawing does not show these depths.
SOCKET_DEPTH = 3.0
CHEEK_PUSH = 2.0
EAR_THICK = 5.0       # half thickness of the ear's plate
EAR_HOLLOW = 5.0

BRIDGE, TIP = side("nose_bridge")[1], side("nose_tip")
MOUTH = front("mouth_corner")[1]
EAR_ROWS = front("ear_top")[1], front("ear_bottom")[1]
EAR_COLUMNS = side("ear_outer")[0], side("ear_front")[0]


def socket():
    """Edge of the eye socket: the eye's box, a quarter larger."""
    o, i, t, b = (front(k) for k in ("eye_outer", "eye_inner", "eye_top", "eye_bottom"))
    return extra("socket", {"offset": (o[0] + i[0]) / 2, "row": (t[1] + b[1]) / 2,
                            "rx": (o[0] - i[0]) / 2 * 1.25, "ry": (b[1] - t[1]) / 2 * 1.25})

# Fitted to the side profile between the forehead and the mouth
NOSE = {"dip": (6, 3), "dip_y": (BRIDGE - 1, 3), "dip_h": (12, 3),
        "y": (TIP[1] + 2, 3), "z": (TIP[0] - 10, 3), "ry": (7, 2), "rz": (9, 2), "tilt": (0, 15),
        "blend": (8, 3), "lip": (1, 2)}
# Fitted to the ear's outline in both views. The plate's outer side is +X
# before it is turned: roll leans the top out, tilt leans it back, yaw opens it.
EAR = {"x": (front("ear_outer")[0] - 16.5, 5), "y": (sum(EAR_ROWS) / 2 - 3.6, 4),
       "z": (sum(EAR_COLUMNS) / 2 + 3.5, 5), "ry": ((EAR_ROWS[1] - EAR_ROWS[0]) / 2 - 0.9, 4),
       "rz": ((EAR_COLUMNS[1] - EAR_COLUMNS[0]) / 2 + 0.5, 4),
       "lobe_y": (12, 4), "lobe_z": (4, 4), "lobe_r": (13, 3),
       "tilt": (-8, 10), "yaw": (-30, 15), "roll": (-15, 8)}


def ramp(t):
    """0 below 0, 1 above 1, smooth between."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def pixels(p):
    """Distance from the middle, image row, side-view column."""
    return np.abs(p[:, 0]) / S, FLOOR - p[:, 1] / S, p[:, 2] / S + SIDE_Z


def bump(x, y, cx, cy, rx, ry):
    return np.exp(-((x - cx) / rx) ** 2 - ((y - cy) / ry) ** 2)


def face_relief(n):
    eye = socket()
    cheek_x, cheek_y = front("cheek")

    def amount(p):
        x, y, z = pixels(p)
        # A shallow floor for a painted eye: a clear edge under the brow, fading
        # out below into the cheek. A rim all round looks like a bare skull.
        down = y - eye["row"]
        ry = eye["ry"] * np.where(down > 0, 1.25, 1.0)
        r = np.hypot((x - eye["offset"]) / eye["rx"], down / ry)
        push = -SOCKET_DEPTH * ramp((1.25 - r) / 0.9)
        push += CHEEK_PUSH * bump(x, y, cheek_x, cheek_y, 20, 14)
        push -= n["dip"] * bump(x, y, 0, n["dip_y"], 18, n["dip_h"])
        push += n["lip"] * bump(x, y, 0, MOUTH - 2.8, 22, 9)
        return push * ramp((z - 675) / 25) * S       # front of the head only
    return amount


def with_face(base, n):
    shape = sdf.displace(base, face_relief(n), 8 * S)
    nose = (sdf.ellipsoid(7 * S, n["ry"] * S, n["rz"] * S).rotate(x=n["tilt"])
            .translate(0, (FLOOR - n["y"]) * S, (n["z"] - SIDE_Z) * S))
    return sdf.smooth_union(shape, nose, n["blend"] * S)


CHIN_AT = side("chin")
# A ball at the tip of the chin, fitted to the side profile below the mouth
CHIN = {"y": (CHIN_AT[1] - 11, 4), "z": (CHIN_AT[0] - 9, 4), "r": (10, 2), "blend": (18, 4)}


def with_chin(base, c):
    ball = (sdf.sphere(max(c["r"], 4) * S)
            .translate(0, (FLOOR - c["y"]) * S, (c["z"] - SIDE_Z) * S))
    return sdf.smooth_union(base, ball, max(c["blend"], 6) * S)


def fit_chin(base, points):
    p = outline.arrays(points["side"], "fit")
    p = p[(p[:, 1] > front("mouth_middle")[1] + 8) & (p[:, 0] > CHIN_AT[0] - 25)]
    target = outline.to_metres("side", p)

    def residual(c):
        shape = with_chin(base, c)
        shape = sdf.SDF(shape.fn, (-0.02, *shape.lo[1:]), (0.02, *shape.hi[1:]))
        return silhouette_distance(shape, "side", target, 21) / S
    return tune(CHIN, residual)


def ear(e, hollow=True):
    """The right-hand ear in the front view (+X)."""
    plate = sdf.disc(EAR_THICK * S, e["ry"] * S, e["rz"] * S)
    lobe = (sdf.disc(EAR_THICK * S, e["lobe_r"] * S, e["lobe_r"] * 0.9 * S)
            .translate(0, -e["lobe_y"] * S, e["lobe_z"] * S))
    shape = sdf.smooth_union(plate, lobe, 8 * S)
    if hollow:
        bowl = (sdf.ellipsoid(EAR_HOLLOW * S, e["ry"] * 0.62 * S, e["rz"] * 0.58 * S)
                .translate(EAR_THICK * S, 0, e["rz"] * 0.12 * S))
        shape = sdf.smooth_subtract(shape, bowl, 5 * S)
    return (shape.rotate(x=e["tilt"], y=e["yaw"], z=e["roll"])
            .translate(e["x"] * S, (FLOOR - e["y"]) * S, (e["z"] - SIDE_Z) * S))


def tune(table, residual):
    keys = list(table)
    x0, spread = np.array(list(table.values()), float).T
    named = lambda x: dict(zip(keys, x))

    def full(x):
        off = (x - x0) / spread
        # Free within about two spreads, then held back firmly
        return np.concatenate([residual(named(x)), 0.15 * off,
                               2 * np.maximum(np.abs(off) - 2, 0)])
    x, _ = least_squares(full, x0, np.full(len(x0), 0.05), rounds=30)
    return named(x)


def fit_nose(base, points):
    p = outline.arrays(points["side"], "nose", "fit")
    p = p[(p[:, 0] > NOSE_COLUMN) & (p[:, 1] > BRIDGE - 32) & (p[:, 1] < front("mouth_middle")[1] + 13.5)]
    target = outline.to_metres("side", p)
    # Only the middle of the face forms this profile
    def residual(n):
        shape = with_face(base, n)
        shape = sdf.SDF(shape.fn, (-0.02, *shape.lo[1:]), (0.02, *shape.hi[1:]))
        return silhouette_distance(shape, "side", target, 21) / S
    return tune(NOSE, residual)


def fit_ear(points):
    side = outline.to_metres("side", outline.EAR_SIDE)
    front = outline.to_metres("front", outline.arrays(points["front"], "ear")[::3])

    def residual(e):
        shape = ear(e, hollow=False)
        return np.concatenate([silhouette_distance(shape, "side", side, 48),
                               0.8 * silhouette_distance(shape, "front", front, 48)]) / S
    return tune(EAR, residual)


def build_head(nose, ears, base):
    return sdf.smooth_union(with_face(base, nose), sdf.mirror_x(ear(ears)), 9 * S)


def show(title, values):
    print(f"{title}: " + "  ".join(f"{k} {v:.1f}" for k, v in values.items()))


def main():
    points = outline.measure_head(picture())
    parts = json.loads((OUT / "skull.json").read_text())["parts"]
    base = skull(np.array(list(parts.values())))
    chin = fit_chin(base, points) if extra("chin", True) else None
    if chin:
        base = with_chin(base, chin)
        show("chin", chin)
    nose, ears = fit_nose(base, points), {**fit_ear(points), **extra("ear", {})}
    show("nose", nose)
    show("ear", ears)
    shape = build_head(nose, ears, base)
    mesh = mesh_sdf(shape, 150, relax=6)
    r = examine(mesh, shape)
    report("head", r)
    print(f"left/right difference {asymmetry(mesh) * 1000:.6f} mm\n")

    result, edges = compare(mesh, points)
    # The ear lies inside the head's side silhouette, so draw it on its own
    lone = mesh_sdf(ear(ears), 50)
    edges["side_ear"] = mask_edge(mesh_mask(lone, "side"), "side")
    d = np.linalg.norm(outline.EAR_SIDE[:, None] - edges["side_ear"][None], axis=2).min(1)
    result["side", "ear"] = (d, outline.EAR_SIDE)
    print(f"Outline error, mesh against picture (1 pixel = {S * 1000:.2f} mm)")
    for (view, kind), (d, p) in result.items():
        w = p[d.argmax()]
        print(f"  {view:5} {kind:5} {len(d):4} points  avg {d.mean():.2f}  "
              f"95% {np.percentile(d, 95):.2f}  max {d.max():.2f} px at ({w[0]:.0f}, {w[1]:.0f})")
    write_obj(OUT / "head.obj", mesh, shape, "head")
    (OUT / "head.json").write_text(json.dumps({"nose": nose, "ear": ears, "chin": chin}, indent=1))
    np.savez(OUT / "head_overlay.npz", edge_front=edges["front"],
             edge_side=np.concatenate([edges["side"], edges["side_ear"]]),
             half_width=outline.arrays(outline.measure(picture())["front"], "fit"),
             guess_side=outline.arrays(points["side"], "guess"))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
