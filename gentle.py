"""How gently a face turns: the angles between neighbouring facets of its front.

    python gentle.py --character <id>            lists the angles
    python gentle.py --character <id> --fair     moves corners in depth until neighbours
                                                 differ as little as possible, and prints them

A drawn face is lit almost evenly: from the brow to the chin the light falls by a tenth.
Facets that turn much from one to the next break it into patches, however well the
outline fits. So a face has few facets, and small angles between them.
Works on characters/<id>/body/cage.txt. The front of the face is what lies between the
corners named in its [paint] line `face <corner> ...`; its line `keep <corner> ...` names those whose
depth was measured in the side view. The nose is left out: it may stand out.
"""
import sys

import numpy as np

import cage
from subject import CHARACTER_DIR

STIFF = 2.2         # degrees that a pixel away from the laid depth is worth


def front(c, corners):
    """Triangles of both halves, as indices of (x, up, forwards), and the corners' names."""
    names = sorted(corners)
    p = np.array([[c.points[n][0], -c.points[n][1], c.points[n][2]] for n in names])
    at, middle = {n: i for i, n in enumerate(names)}, p[:, 0] == 0
    tris = [[at[f[0]], at[f[k]], at[f[k + 1]]] for f in c.faces if set(f) <= corners for k in range(1, len(f) - 1)]
    n = len(names)
    return names, p, np.array(tris + [[i if middle[i] else i + n for i in t] for t in tris])


def angles(p, tris, pairs):
    q = np.concatenate([p, p * (-1, 1, 1)])
    v = np.cross(q[tris[:, 1]] - q[tris[:, 0]], q[tris[:, 2]] - q[tris[:, 0]])
    v /= np.linalg.norm(v, axis=1)[:, None]
    v *= np.sign(v[:, 2:])
    return np.degrees(np.arccos(np.clip((v[pairs[:, 0]] * v[pairs[:, 1]]).sum(1), -1, 1)))


def main():
    file = CHARACTER_DIR / "body" / "cage.txt"
    tables, paint = cage.own(file.read_text("utf8"))
    look = {v[0]: v[1:] for v in paint if v[0] != "region"}
    if "face" not in look:
        sys.exit(f"{file} has no `face` line in [paint]")
    names, p, tris = front(cage.Cage(tables), set(look["face"]))
    half = len(tris) // 2
    pairs = np.array([(i, j) for i in range(half) for j in range(i + 1, len(tris)) if len(set(tris[i]) & set(tris[j])) == 2])
    if "--fair" in sys.argv:
        free = [i for i, n in enumerate(names) if n not in look.get("keep", [])]
        cost = lambda z: (angles(np.c_[p[:, :2], z], tris, pairs) ** 2).sum() + ((z - p[:, 2]) ** 2).sum() * STIFF ** 2 * 4
        z = p[:, 2].copy()
        for step in (1, 0.5, 0.25, 0.1):
            better = True
            while better:
                better = False
                for i in free:
                    for d in (step, -step):
                        t = z.copy()
                        t[i] += d
                        if cost(t) < cost(z) - 1e-6:
                            z, better = t, True
        for i in free:
            print(f"   {names[i]:4} depth {p[i, 2]:7.1f} -> {z[i]:7.1f}")
        p = np.c_[p[:, :2], z]
    a = angles(p, tris, pairs)
    print(f"face of {half * 2} triangles: neighbours turn {a.mean():.0f} degrees on average, {a.max():.0f} at most")
    for k in np.argsort(-a)[:5]:
        shared = sorted({names[i % len(names)] for i in set(tris[pairs[k, 0]]) & set(tris[pairs[k, 1]])})
        print(f"   {a[k]:4.0f} degrees along {' - '.join(shared)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
