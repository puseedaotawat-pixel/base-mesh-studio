"""Stage 2: a simple skull form fitted to the reference's front and side outlines.

    python make_head.py <id>      runs this and every later step
"""
import json
import sys

import numpy as np

import checks
import outline
import sdf
from build import examine, report
from fit import least_squares, silhouette_distance
from mesher import mesh_sdf, write_obj
from subject import FLOOR, OUT, SCALE, SIDE_Z, RESAMPLED, picture

S = SCALE

# Ellipsoids blended together one after another. Pixels: y = image row,
# z = side-view column, x = sideways offset (a mirrored pair when not 0).
#             x    y    z   rx  ry  rz  tilt blend
START = {
    "cranium": (0, 172, 662, 97, 97, 98, 0, 0),
    "face":    (0, 222, 700, 78, 72, 62, 0, 40),
    "jaw":     (0, 268, 706, 50, 31, 44, 0, 30),
    "cheek":   (42, 246, 706, 38, 40, 46, 0, 30),
}
FIELDS = ("x", "y", "z", "rx", "ry", "rz", "tilt", "blend")
SPREAD = (15, 20, 20, 15, 15, 15, 15, 15)     # how far a value may easily wander
LOW = (0, 0, 0, 22, 22, 22, -45, 35)
HIGH = (90, 999, 999, 130, 130, 130, 45, 90)
FREE = np.array([[f != "x" or v[0] > 0 for f in FIELDS] for v in START.values()])
FREE[0, 6:] = False           # a near-round cranium has no meaningful tilt
PRIOR = 0.3
SURFACE_WEIGHT = 1.0
# Smaller parts or tighter blends match the outlines as well, but leave dips
MIN_BIG, MIN_BLEND, MIN_SMALL = 65, 50, 30


def skull(values):
    """values: one row per part, in the order of START and FIELDS."""
    shape = None
    for x, y, z, rx, ry, rz, tilt, blend in values:
        part = sdf.ellipsoid(rx * S, ry * S, rz * S).rotate(x=tilt)
        right = part.translate(x * S, (FLOOR - y) * S, (z - SIDE_Z) * S)
        # Join the pair first: blending one side after the other is lopsided
        placed = sdf.smooth_union(right, right.translate(-2 * x * S), blend * S) if x else right
        shape = sdf.smooth_union(shape, placed, blend * S) if shape else placed
    return shape


def proportion(points):
    """Half width and depth of this head compared with the one START was made for."""
    if not RESAMPLED:
        return 1.0, 1.0
    half = max(x for x, y, k in points["front"] if y < 200)
    z = [x for x, y, k in points["side"] if y < 200]
    return half / 98.5, (max(z) - min(z)) / 206


def fit_skull(points, every=4):
    """Uses every 4th measured point; compare() afterwards uses them all."""
    start = np.array(list(START.values()), float)
    wide, deep = proportion(points)
    start[:, [0, 3]] *= wide
    start[:, 5] *= deep
    start[:, 2] = 667 + (start[:, 2] - 667) * deep
    small = min(wide, deep)
    lo, hi, spread = (np.tile(np.array(v, float), (len(start), 1))[FREE]
                      for v in (LOW, HIGH, SPREAD))
    # The two big parts must stay big, or they turn into ridges on the forehead
    big = np.tile(np.array(LOW, float), (len(start), 1))
    big[:, 3:6], big[:, 7] = MIN_SMALL * small, MIN_BLEND * small
    big[:2, 3:6] = MIN_BIG * small
    lo = big[FREE]
    x0 = start[FREE]
    targets = []
    for view in ("front", "side"):
        for kind, w in (("fit", 1.0), ("guess", 0.4)):
            p = outline.arrays(points[view], kind)[::every]
            if len(p):
                targets.append((view, outline.to_metres(view, p), w))

    surface = outline.assumed_surface(points)

    def unpack(x):
        values = start.copy()
        values[FREE] = np.clip(x, lo, hi)
        return values

    def residual(x):
        shape = skull(unpack(x))
        r = [w * silhouette_distance(shape, v, p, 48) / S for v, p, w in targets]
        # Weak pull to the start (and into the limits): settles what outlines
        # cannot decide, such as how two overlapping ellipsoids share a surface
        r.append(SURFACE_WEIGHT * shape(surface) / S)
        return np.concatenate(r + [PRIOR * (x - x0) / spread, x - np.clip(x, lo, hi)])

    x, _ = least_squares(residual, x0, np.full(len(x0), 0.05), rounds=40)
    return unpack(x)


# --- independent check: draw the finished mesh and compare pictures ---------
ZOOM = 4                      # drawn pixels per image pixel
WINDOW = {"front": (-120, 60, 120, 320), "side": (550, 60, 790, 320)}


def mesh_mask(mesh, view):
    x0, y0, x1, y1 = WINDOW[view]
    v = mesh.vertices
    across = v[:, 0] / S if view == "front" else v[:, 2] / S + SIDE_Z
    p = np.stack([across - x0, FLOOR - v[:, 1] / S - y0], 1) * ZOOM
    mask = np.zeros(((y1 - y0) * ZOOM, (x1 - x0) * ZOOM), bool)
    for tri in p[mesh.triangles]:
        lo = np.floor(tri.min(0)).astype(int)
        hi = np.ceil(tri.max(0)).astype(int) + 1
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0]) + 0.5, np.arange(lo[1], hi[1]) + 0.5)
        e = [(b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])
             for a, b in zip(tri, np.roll(tri, -1, 0))]
        mask[lo[1]:hi[1], lo[0]:hi[0]] |= (np.minimum.reduce(e) >= 0) | (np.maximum.reduce(e) <= 0)
    return mask


def mask_edge(mask, view):
    """Outline points of a mask, in image pixels."""
    x0, y0 = WINDOW[view][:2]
    y, x = np.nonzero(mask[:, 1:] != mask[:, :-1])
    v, u = np.nonzero(mask[1:] != mask[:-1])
    p = np.concatenate([np.stack([x + 1, y + 0.5], 1), np.stack([u + 0.5, v + 1], 1)])
    return p / ZOOM + (x0, y0)


def compare(mesh, points):
    """Distance (pixels) from each measured point to the drawn mesh's outline."""
    result, edges = {}, {}
    for view in ("front", "side"):
        edges[view] = edge = mask_edge(mesh_mask(mesh, view), view)
        for kind in dict.fromkeys(q[2] for q in points[view]):
            p = outline.arrays(points[view], kind)
            if len(p):
                d = np.linalg.norm(p[:, None] - edge[None], axis=2).min(1)
                result[view, kind] = (d, p)
    return result, edges


def main():
    points = outline.measure(picture())
    values = fit_skull(points)
    print("Fitted numbers (pixels, degrees)\n  " + " " * 8 + "".join(f"{f:>7}" for f in FIELDS))
    for part, v in zip(START, values):
        print(f"  {part:8}" + "".join(f"{n:7.1f}" for n in v))
    print()

    shape = skull(values)
    mesh = mesh_sdf(shape, 52)
    r = examine(mesh, shape)
    report("skull", r)
    size = np.ptp(mesh.vertices, axis=0)
    print(f"size: {size[0]*100:.1f} wide x {size[1]*100:.1f} high x {size[2]*100:.1f} deep cm;"
          f" left/right difference {asymmetry(mesh)*1000:.6f} mm\n")

    depth, y = groove(shape)
    print(f"groove down the face: {depth:.2f} px" + (f" at row {y}" if depth else ""))
    print(f"deepest ripple in the cranium: {ripple(shape):.2f} px")
    print("deepest dip in a level cut of the face: %.2f px at row %s" % level_ripple(shape))
    gap = np.abs(shape(outline.assumed_surface(points))) / S
    print(f"against the assumed rounded sections: avg {gap.mean():.2f} max {gap.max():.2f} px\n")
    result, edges = compare(mesh, points)
    print(f"Outline error, mesh against picture (1 pixel = {S*1000:.2f} mm)")
    for (view, kind), (d, p) in result.items():
        w = p[d.argmax()]
        print(f"  {view:5} {kind:5} {len(d):4} points  avg {d.mean():.2f}  "
              f"95% {np.percentile(d, 95):.2f}  max {d.max():.2f} px at ({w[0]:.0f}, {w[1]:.0f})")
    write_obj(OUT / "skull.obj", mesh, shape, "skull")
    (OUT / "skull.json").write_text(json.dumps(
        {"fields": FIELDS,
         "parts": dict(zip(START, np.round(values, 3).tolist())),
         "error_px": {f"{v} {k}": [round(float(d.mean()), 3), round(float(d.max()), 3)]
                      for (v, k), (d, _) in result.items()}}, indent=1))
    np.savez(OUT / "skull_overlay.npz",
             **{f"edge_{v}": e for v, e in edges.items()},
             **{f"{k}_{v}": outline.arrays(points[v], k) for v in points
                for k in ("fit", "skip", "guess") if (v, k) in result})
    return 0 if r["ok"] else 1


def groove(shape, rows=range(150, 296, 5)):
    """How far (pixels) the face sinks in the middle: nothing beside the centre
    line may stick out further forward than what lies nearer to it."""
    x = np.arange(0, 100, 2.0) * S
    z = np.arange(shape.lo[2], shape.hi[2], 0.25 * S)
    worst = (0.0, None)
    for y in rows:
        p = np.stack(np.meshgrid(x, [(FLOOR - y) * S], z, indexing="ij"), -1).reshape(-1, 3)
        inside = shape(p).reshape(len(x), len(z)) < 0
        inside = inside[inside.any(1)]
        front = len(z) - inside[:, ::-1].argmax(1)
        if len(front):
            depth = (np.maximum.accumulate(front[::-1])[::-1] - front).max() * 0.25
            worst = max(worst, (float(depth), y), key=lambda w: w[0])
    return worst


def ripple(shape, rows=range(80, 206, 2)):
    """Deepest dip (pixels) in the cranium, which should be convex: cut it with
    upright planes and compare each cut with its own convex hull."""
    r = np.arange(0, 130, 0.25) * S
    worst = 0.0
    for angle in np.radians(range(0, 181, 15)):
        cut = []
        for y in rows:
            p = np.stack([r * np.sin(angle), np.full_like(r, (FLOOR - y) * S),
                          r * np.cos(angle) + (667 - SIDE_Z) * S], 1)
            v = shape(p)
            i = np.argmax(v > 0)
            if v[0] < 0 < i:
                cut.append((y, 0.25 * (i - 1 + v[i - 1] / (v[i - 1] - v[i]))))
        hull = []
        for p in cut:
            while len(hull) > 1 and ((hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1])
                                     >= (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])):
                hull.pop()
            hull.append(p)
        cut, hull = np.array(cut), np.array(hull)
        worst = max(worst, (np.interp(cut[:, 0], hull[:, 0], hull[:, 1]) - cut[:, 1]).max())
    return worst


def level_ripple(shape, rows=range(205, 288, 4)):
    """The same for level cuts through the face: (deepest dip, its row)."""
    r = np.arange(5, 130, 0.25) * S
    angles = np.radians(np.arange(0, 181, 5))
    worst = (0.0, None)
    for y in rows:
        cut = []
        for a in angles:
            v = shape(np.stack([r * np.sin(a), np.full_like(r, (FLOOR - y) * S),
                                r * np.cos(a) + (690 - SIDE_Z) * S], 1))
            i = np.argmax(v > 0)
            if v[0] < 0 < i:
                d = 5 + 0.25 * (i - 1 + v[i - 1] / (v[i - 1] - v[i]))
                cut.append((d * np.sin(a), d * np.cos(a)))
        cut = np.array(cut)
        if len(cut) < 9:
            continue
        # A point is dented if it lies inside a chord joining two others
        dip = 0.0
        for i in range(len(cut)):
            for j in range(i + 2, len(cut)):
                e = cut[j] - cut[i]
                q = cut[i + 1:j] - cut[i]
                side = (e[0] * q[:, 1] - e[1] * q[:, 0]) / np.hypot(*e)
                dip = max(dip, -side.min())
        worst = max(worst, (float(dip), y), key=lambda w: w[0])
    return worst


def asymmetry(mesh):
    v = mesh.vertices
    mirrored = v * (-1, 1, 1)
    return max(np.linalg.norm(v - m, axis=1).min() for m in mirrored)


if __name__ == "__main__":
    sys.exit(main())
