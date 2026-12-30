"""Mesh checks, all returned as numbers."""
from collections import Counter, defaultdict

import numpy as np


def topology(tris):
    """Counts of defects; a closed manifold mesh has zeros everywhere."""
    directed = Counter((int(t[i]), int(t[(i + 1) % 3])) for t in tris for i in range(3))
    edges = Counter()
    for (a, b), c in directed.items():
        edges[min(a, b), max(a, b)] += c
    # Around a good vertex the opposite edges form exactly one loop
    link = defaultdict(list)
    for a, b, c in tris.tolist():
        link[a].append((b, c))
        link[b].append((c, a))
        link[c].append((a, b))
    pinched = sum(_groups(pairs) != 1 for pairs in link.values())
    return {
        "open_edges": sum(c == 1 for c in edges.values()),
        "crowded_edges": sum(c > 2 for c in edges.values()),
        "inconsistent_edges": sum(c > 1 for c in directed.values()),
        "pinched_vertices": pinched,
        "parts": _groups([(int(t[0]), int(x)) for t in tris for x in t[1:]]),
        "euler": len(link) - len(edges) + len(tris),
    }


def _groups(pairs):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        parent[find(a)] = find(b)
    return len({find(x) for x in list(parent)})


def geometry(vertices, tris, shape):
    a, b, c = (vertices[tris[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    area = np.linalg.norm(normal, axis=1) / 2
    outward = shape.gradient((a + b + c) / 3)
    corner = []
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        e, f = q - p, r - p
        cos = (e * f).sum(1) / np.maximum(
            np.linalg.norm(e, axis=1) * np.linalg.norm(f, axis=1), 1e-30)
        corner.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return {
        "inward_faces": int(((normal * outward).sum(1) <= 0).sum()),
        "degenerate_faces": int((area < 1e-12).sum()),
        "min_angle": float(np.min(corner)),
        "volume": float((a * np.cross(b, c)).sum() / 6),
    }


def surface_distance(points, shape, steps=20):
    """Distance to the surface, found by walking each point onto it.

    Needs no formula for the shape, so it works for blends too. The walk
    follows the gradient, so it is an estimate; the sphere tests it.
    """
    p = points.copy()
    for _ in range(steps):
        g = shape.gradient(p)
        p -= shape(p)[:, None] * g / np.maximum((g * g).sum(1), 1e-12)[:, None]
    return np.linalg.norm(p - points, axis=1)
