"""Surface nets: turn an SDF into a closed mesh of quads.

Space is cut into cubes. Each cube the surface passes through gets one vertex
(two or more where separate sheets share a cube, as in the fold behind an ear);
each cube edge the surface crosses gets one quad joining the 4 cubes round it.
"""
from dataclasses import dataclass
from functools import cache

import numpy as np


@dataclass
class Mesh:
    vertices: np.ndarray      # (n, 3) metres
    quads: np.ndarray         # (m, 4) counter-clockwise seen from outside
    raw_vertices: np.ndarray  # before they were moved onto the surface
    cell: float               # cube size, metres

    @property
    def triangles(self):
        """Split each quad along its shorter diagonal."""
        q, v = self.quads, self.vertices
        d = lambda i, j: np.linalg.norm(v[q[:, i]] - v[q[:, j]], axis=1)
        # The tolerance makes equal diagonals always split the same way
        first = (d(0, 2) <= d(1, 3) + 1e-9)[:, None]
        return np.concatenate([np.where(first, q[:, [0, 1, 2]], q[:, [0, 1, 3]]),
                               np.where(first, q[:, [0, 2, 3]], q[:, [1, 2, 3]])])


@cache
def _sheets():
    """For each of the 256 inside/outside patterns of a cube's corners: which
    sheet of surface each of its 12 edges belongs to.

    Corner = x*4 + y*2 + z. Edge = axis*4 + u*2 + v, where u and v are the
    positions along the two axes after `axis`.
    """
    def edge(p, q):
        a = next(i for i in range(3) if p[i] != q[i])
        return a * 4 + p[(a + 1) % 3] * 2 + p[(a + 2) % 3]

    faces = []
    for a in range(3):
        for side in (0, 1):
            ring = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = [0, 0, 0]
                c[a], c[(a + 1) % 3], c[(a + 2) % 3] = side, u, v
                ring.append(tuple(c))
            faces.append(ring)
    table = np.zeros((256, 12), int)
    for case in range(256):
        inside = lambda c: case >> (c[0] * 4 + c[1] * 2 + c[2]) & 1
        sheet = list(range(12))
        for ring in faces:
            cut = [edge(ring[i], ring[(i + 1) % 4]) for i in range(4)
                   if inside(ring[i]) != inside(ring[(i + 1) % 4])]
            if len(cut) == 4:
                # Diagonal corners: always cut each inside corner off. The cube
                # on the other side of this face then decides the same.
                pairs = [(edge(ring[i - 1], ring[i]), edge(ring[i], ring[(i + 1) % 4]))
                         for i in range(4) if inside(ring[i])]
            else:
                pairs = [cut] if cut else []
            for p, q in pairs:
                sheet = [sheet[p] if s == sheet[q] else s for s in sheet]
        table[case] = sheet
    return table


def _project(p, shape, limit, steps):
    """Slide points along the gradient onto the surface, at most `limit` a step."""
    for _ in range(steps):
        g = shape.gradient(p)
        move = shape(p)[:, None] * g / np.maximum((g * g).sum(1), 1e-12)[:, None]
        length = np.linalg.norm(move, axis=1)[:, None]
        p = p - move * np.minimum(1, limit / np.maximum(length, 1e-30))
    return p


def mesh_sdf(shape, resolution=20, relax=4):
    """resolution = number of cubes along the longest side of the bounding box.

    relax = rounds of evening out the quads; more is smoother but slowly
    spreads vertices away from small details.
    """
    size = shape.hi - shape.lo
    # Not exactly `resolution`: if grid lines touched the surface at its extremes,
    # several cubes would put their vertex on the same spot (zero-area faces).
    cell = size.max() / (resolution - 0.382)
    # Whole cubes centred on the box, so symmetric shapes give symmetric meshes
    n = np.ceil(size / cell - 1e-9).astype(int) + 2
    origin = (shape.lo + shape.hi) / 2 - n * cell / 2
    axes = [origin[a] + cell * np.arange(n[a] + 1) for a in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    value = shape(points.reshape(-1, 3)).reshape(n + 1)
    inside = value < 0
    if not inside.any():
        raise ValueError("no surface found: shape is empty or thinner than a cube")
    for a in range(3):
        if np.take(inside, [0, -1], axis=a).any():
            raise ValueError("surface reaches the edge of the grid: bounds too small")

    # Vertex = mean of the points where the cube's edges cross that sheet
    pattern = np.zeros(n, int)
    for c in range(8):
        x, y, z = c >> 2, c >> 1 & 1, c & 1
        pattern |= inside[x:x + n[0], y:y + n[1], z:z + n[2]].astype(int) << c
    sheets = _sheets()
    crossings = []
    for a in range(3):
        u, v = (a + 1) % 3, (a + 2) % 3
        low = [slice(None)] * 3
        high = [slice(None)] * 3
        low[a], high[a] = slice(None, -1), slice(1, None)
        v0, v1 = value[tuple(low)], value[tuple(high)]
        ijk = np.argwhere(inside[tuple(low)] != inside[tuple(high)])
        f0, f1 = v0[tuple(ijk.T)], v1[tuple(ijk.T)]
        point = origin + ijk * cell
        point[:, a] += cell * f0 / (f0 - f1)
        around = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            c = ijk.copy()
            c[:, u] += du
            c[:, v] += dv
            sheet = sheets[pattern[tuple(c.T)], a * 4 - du * 2 - dv]
            around.append(np.ravel_multi_index(tuple(c.T), n) * 12 + sheet)
        crossings.append((np.stack(around, 1), point, f0 < 0))

    keys = np.concatenate([c[0] for c in crossings])
    used, quads = np.unique(keys, return_inverse=True)
    quads = quads.reshape(-1, 4)
    raw = np.zeros((len(used), 3))
    np.add.at(raw, quads, np.concatenate([c[1] for c in crossings])[:, None])
    raw /= np.bincount(quads.ravel())[:, None]
    leaving = np.concatenate([c[2] for c in crossings])[:, None]
    quads = np.where(leaving, quads, quads[:, ::-1])

    # Averaging pulls vertices slightly inside curves: move them back onto the
    # surface. In between, pull each towards its neighbours to even out the quads.
    p = _project(raw, shape, cell / 2, 2)
    ends = np.concatenate([quads[:, [i, (i + 1) % 4]] for i in range(4)])
    degree = np.bincount(ends[:, 0], minlength=len(p))[:, None]
    for _ in range(relax):
        near = np.zeros_like(p)
        np.add.at(near, ends[:, 0], p[ends[:, 1]])
        p = _project((p + near / degree) / 2, shape, cell / 2, 2)
    p = _project(p, shape, cell / 2, 6)
    return Mesh(p, quads, raw, cell)


def face_normals(mesh):
    """Vertex normals averaged from the faces round them, larger faces count more."""
    a, b, c, d = (mesh.vertices[mesh.quads[:, i]] for i in range(4))
    normal = np.zeros_like(mesh.vertices)
    np.add.at(normal, mesh.quads, np.cross(c - a, d - b)[:, None])
    return normal


def write_obj(path, mesh, shape, name):
    """OBJ keeps the quads, which are easier to edit than triangles.

    shape gives exact normals for a fine mesh. Pass None for a low-poly one:
    there the exact normal at a point misrepresents the large faces round it.
    """
    normal = shape.gradient(mesh.vertices) if shape else face_normals(mesh)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(f"# metres, Y up, facing +Z\no {name}\ns 1\n")
        f.writelines("v %.7f %.7f %.7f\n" % tuple(v) for v in mesh.vertices)
        f.writelines("vn %.5f %.5f %.5f\n" % tuple(v) for v in normal)
        f.writelines("f " + " ".join(f"{i}//{i}" for i in q) + "\n"
                     for q in mesh.quads + 1)
