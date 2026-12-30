"""Stage 5: move the low-poly head's points until its outline matches the picture.

    python make_head.py <id>

Each round finds which edges form the outline, measures how far every picture
point is from them, and solves for the smallest smooth set of moves that closes
the gaps. Moves are measured from the stage 4 head, so nothing drifts away.
"""
import sys

import numpy as np

import outline
from mesher import Mesh, write_obj
from subject import FLOOR, OUT, SCALE as S, SIDE_Z, picture
from skull import mask_edge, mesh_mask
from template import assess, load_head, show

SMOOTH = 1.2      # neighbours move together
STAY = 0.02       # every point prefers its old place
WEIGHT = {"fit": 1.0, "ear": 1.0, "nose": 1.0, "guess": 0.2}


def flat(p, view):
    """Mesh points as picture pixels of a view (front: offset from the middle)."""
    across = p[:, 0] / S if view == "front" else p[:, 2] / S + SIDE_Z
    return np.stack([across, FLOOR - p[:, 1] / S], 1)


def outline_edges(p, quads, view):
    """Edges on the outside of the head as seen in a view."""
    a, b, c, d = (p[quads[:, i]] for i in range(4))
    toward = np.cross(c - a, d - b)[:, 2 if view == "front" else 0] > 0
    sides = {}
    for q, t in zip(quads.tolist(), toward):
        for i in range(4):
            e = (q[i], q[(i + 1) % 4])
            sides.setdefault((min(e), max(e)), []).append(t)
    turn = np.array([e for e, t in sides.items() if len(t) == 2 and t[0] != t[1]])
    # The nose or an ear in front of the head turns away too: keep the outer ones
    drawn = mask_edge(mesh_mask(Mesh(p, quads, p, 0), view), view)
    f = flat(p, view)
    middle = (f[turn[:, 0]] + f[turn[:, 1]]) / 2
    return turn[np.linalg.norm(middle[:, None] - drawn[None], axis=2).min(1) < 1.0]


def pulls(p, edges, view, target, weight):
    """One linear condition per picture point: the nearest place on the nearest
    edge should move by `gap` along `n`."""
    f = flat(p, view)
    a, b = f[edges[:, 0]], f[edges[:, 1]]
    ab = b - a
    t = np.clip(((target[:, None] - a) * ab).sum(2) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    near = a + t[..., None] * ab
    dist = np.linalg.norm(target[:, None] - near, axis=2)
    e = dist.argmin(1)
    r = np.arange(len(target))
    n = np.stack([-ab[e, 1], ab[e, 0]], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    gap = ((target - near[r, e]) * n).sum(1)
    rows = []
    for k in np.nonzero(dist[r, e] < 8)[0]:
        rows.append((edges[e[k]], t[k, e[k]], n[k], gap[k], weight, view))
    return rows


def solve(p, start, rows, quads, twin):
    n = len(p)
    ata = np.zeros((3 * n, 3 * n))
    atb = np.zeros(3 * n)
    move = (p - start) / S
    for (i, j), t, d, gap, w, view in rows:
        axis = 0 if view == "front" else 2
        for mirrored in (False, True):
            a, b = (twin[i], twin[j]) if mirrored else (i, j)
            across = -d[0] if mirrored and view == "front" else d[0]
            idx = np.array([3 * a + axis, 3 * a + 1, 3 * b + axis, 3 * b + 1])
            # Image rows run downwards
            c = np.array([(1 - t) * across, -(1 - t) * d[1], t * across, -t * d[1]])
            np.add.at(ata, (idx[:, None], idx[None]), w * np.outer(c, c))
            np.add.at(atb, idx, w * c * (gap + c @ move.ravel()[idx]))
    lap = np.zeros((n, n))
    for i in range(4):
        lap[quads[:, i], quads[:, (i + 1) % 4]] = 1
    lap = np.maximum(lap, lap.T)
    lap = np.eye(n) - lap / lap.sum(1)[:, None]
    keep = SMOOTH * lap.T @ lap + STAY * np.eye(n)
    for a in range(3):
        ata[a::3, a::3] += keep
    move = np.linalg.solve(ata, atb).reshape(-1, 3)
    move = (move + move[twin] * (-1, 1, 1)) / 2
    return start + move * S


def refine(start, quads, twin, ear_rim, points, rounds=16):
    p = start.copy()
    rim = np.stack([ear_rim, np.roll(ear_rim, -1)], 1)
    for _ in range(rounds):
        rows = []
        for view in ("front", "side"):
            edges = outline_edges(p, quads, view)
            for kind, w in WEIGHT.items():
                # Every other point; the report afterwards uses all of them
                target = outline.arrays(points[view], kind)[::2]
                if len(target):
                    rows += pulls(p, edges, view, target, w)
        rows += pulls(p, rim, "side", outline.EAR_SIDE, 2.0)
        p = solve(p, start, rows, quads, twin)
    return p


def rim_error(p, ear_rim):
    rim = np.stack([ear_rim, np.roll(ear_rim, -1)], 1)
    f = flat(p, "side")
    a, ab = f[rim[:, 0]], f[rim[:, 1]] - f[rim[:, 0]]
    q = outline.EAR_SIDE[:, None]
    t = np.clip(((q - a) * ab).sum(2) / (ab * ab).sum(1), 0, 1)
    return np.linalg.norm(q - a - t[..., None] * ab, axis=2).min(1)


def main():
    data = np.load(OUT / "template.npz")
    start, quads, twin, rim = (data[k] for k in ("p", "quads", "twin", "ear_rim"))
    whole = load_head()[1]
    points = outline.measure_head(picture())
    p = refine(start, quads, twin, rim, points)
    before, old = assess(start, quads, whole, points)
    after, new = assess(p, quads, whole, points)
    show("refined", after)

    print("\nOutline error in pixels    before avg / max    after avg / max")
    table = [(f"{v} {k}", before["outline"][v, k][0], after["outline"][v, k][0])
             for v, k in after["outline"]]
    table.append(("side ear", rim_error(start, rim), rim_error(p, rim)))
    for name, b, a in table:
        print(f"  {name:14}{b.mean():16.2f} / {b.max():.2f}{a.mean():15.2f} / {a.max():.2f}")
    moved = np.linalg.norm(p - start, axis=1) / S
    print(f"points moved: avg {moved.mean():.2f}  max {moved.max():.2f} px")

    write_obj(OUT / "refined.obj", Mesh(p, quads, p, 0), None, "head_lowpoly")
    np.savez(OUT / "refined.npz", p=p, quads=quads, twin=twin, ear_rim=rim)
    np.savez(OUT / "refined_overlay.npz", edge_front=new["front"], edge_side=new["side"],
             skip_front=old["front"], skip_side=old["side"],
             half_width=np.load(OUT / "head_overlay.npz")["half_width"])
    return 0 if after["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
