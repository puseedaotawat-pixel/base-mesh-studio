"""The model with its arms down, bent the way LowPoly Studio bends it (its scene/skin.ts).

The picture shows the arms hanging, the model is built with them level. Clothes round the
shoulder are therefore laid where the picture shows them and brought up from there
(raised, in facet_wear.py), and compare.py takes the arms down again (hang).
Everything in pixels of the character's picture: x from the middle, up from the sole.
"""
import numpy as np

ARM = 0.085         # what is this far above or below the joint, in shares of the height, is no arm


def shoulder(body, scale):
    """The joint of the body's own rig."""
    cut = next(c["points"] for c in body["skin"]["cuts"] if c["joint"] == "Shoulder.L")
    return np.array([cut[0][0], (cut[0][1] + cut[1][1]) / 2]) * scale


def triangles_of(faces):
    return np.array([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)])


def arm_share(p, joint):
    """How much each corner of the body follows its arm, as LowPoly Studio works it out (scene/skin.ts)."""
    near = ARM * np.ptp(p[:, 1])
    past, off = np.abs(p[:, 0]) - joint[0], np.hypot(p[:, 1] - joint[1], p[:, 2] - np.median(p[(np.abs(p[:, 0]) > joint[0]) & (np.abs(p[:, 1] - joint[1]) < near), 2]))
    beside = np.abs(p[:, 1] - joint[1]) < near        # not the feet or long ears, which are as far out
    limb = np.sort(off[beside & (past > 0) & (past < 0.3 * np.abs(p[:, 0]).max())])
    radius = limb[int(len(limb) * 0.6)]
    t = np.clip((past + radius / 2) / radius, 0, 1)
    t = t * t * (3 - 2 * t)
    return np.where(beside, np.where(off < 1.6 * radius, t, past > 0), 0)


def worn_share(p, faces, body, tris, share):
    """Clothes: as the nearest place on the skin, then evened out along their own edges."""
    a, b, c = (body[tris[:, i]][None] for i in range(3))
    q, best, out = p[:, None], np.full(len(p), np.inf), np.zeros(len(p))
    n = np.cross(b - a, c - a)
    n2 = np.maximum((n * n).sum(-1), 1e-12)
    u = (np.cross(b - q, c - q) * n).sum(-1) / n2
    v = (np.cross(c - q, a - q) * n).sum(-1) / n2
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    s = share[tris]
    options = [(np.where(inside, ((q - a) * n).sum(-1) ** 2 / n2, np.inf), u * s[:, 0] + v * s[:, 1] + (1 - u - v) * s[:, 2])]
    for i, j, e, f in ((0, 1, a, b), (1, 2, b, c), (2, 0, c, a)):
        k = np.clip(((q - e) * (f - e)).sum(-1) / np.maximum(((f - e) ** 2).sum(-1), 1e-12), 0, 1)
        options.append((((e + k[..., None] * (f - e) - q) ** 2).sum(-1), (1 - k) * s[:, i] + k * s[:, j]))
    for d, t in options:
        i = d.argmin(1)
        row = np.arange(len(p))
        nearer = d[row, i] < best
        best, out = np.where(nearer, d[row, i], best), np.where(nearer, t[row, i], out)
    f = np.array(faces)
    edges = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(p)), 1)
    for _ in range(2):
        near = np.bincount(edges[:, 0], out[edges[:, 1]], len(p)) + np.bincount(edges[:, 1], out[edges[:, 0]], len(p))
        out = 0.5 * out + 0.5 * near / count
    return out


def down(marks, sole, joint):
    """The turn of a level upper arm to how it hangs in the picture: (matrix, where the axis starts, its new place)."""
    way = (marks[1] - marks[0]) / np.linalg.norm(marks[1] - marks[0])
    start = np.array([marks[0][0], sole - marks[0][1]])
    return np.array([[way[0], way[1]], [-way[1], way[0]]]), np.array([joint[0], start[1]]), start


def hang(p, share, joint, marks, sole):
    """The level arms as they hang in the picture, bent at the elbow as there. The hand goes on straight."""
    side, q = np.where(p[:, 0] < 0, -1, 1), np.stack([np.abs(p[:, 0]), p[:, 1]], 1)
    turn, level, start = down(marks, sole, joint)
    arm = (q - level) @ turn.T + start
    far = np.linalg.norm(marks[1] - marks[0])
    lower, _, elbow = down(marks[1:], sole, joint)
    t = np.clip((q[:, 0] - joint[0] - far + 8) / 16, 0, 1)[:, None]
    arm = (1 - t) * arm + t * ((q - level - (far, 0)) @ lower.T + elbow)
    t = share[:, None]
    q = (1 - t) * q + t * arm
    return np.stack([side * q[:, 0], q[:, 1], p[:, 2]], 1)


def raised(wanted, p, faces, skin, joint, marks, sole):
    """Clothes round the shoulder: the places on the level model that come to lie where they are
    `wanted` when the arms hang. p = a first guess."""
    turn, level, start = down(marks, sole, joint)
    side, goal = np.where(wanted[:, 0] < 0, -1, 1), np.stack([np.abs(wanted[:, 0]), wanted[:, 1]], 1)
    p, near = p.copy(), np.abs(p[:, 0]) < joint[0] + 0.7 * np.linalg.norm(marks[1] - marks[0])
    for _ in range(12):
        t = worn_share(p, faces, *skin)[:, None, None]
        m = (1 - t) * np.eye(2) + t * turn
        move = t[:, 0] * (start - level @ turn.T)
        q = np.linalg.solve(m, (goal - move)[..., None])[..., 0]
        q = np.where(near[:, None], q, np.stack([np.abs(p[:, 0]), p[:, 1]], 1))
        p[:, 0], p[:, 1] = 0.5 * p[:, 0] + 0.5 * side * q[:, 0], 0.5 * p[:, 1] + 0.5 * q[:, 1]
    return p


def covered(p, polygons, over, over_faces):
    """Which facets of the body are not drawn under one worn piece (LowPoly Studio's scene/cover.ts):
    from the middle and from every corner, straight out of the skin, the piece is met within a tenth
    of the body's height."""
    n = np.array([sum(np.cross(p[f[i]] - p[f[0]], p[f[i + 1]] - p[f[0]]) for i in range(1, len(f) - 1)) for f in polygons])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    corner = np.zeros_like(p)
    for f, q in zip(polygons, n):
        corner[f] += q
    corner /= np.maximum(np.linalg.norm(corner, axis=1), 1e-9)[:, None]
    u, e1, e2 = over[over_faces[:, 0]], over[over_faces[:, 1]] - over[over_faces[:, 0]], over[over_faces[:, 2]] - over[over_faces[:, 0]]
    reach = 0.1 * np.ptp(p[:, 1])

    def met(start, way):
        h = np.cross(way[:, None], e2[None])
        det = (e1[None] * h).sum(-1)
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        s = start[:, None] - u[None]
        x = (s * h).sum(-1) / det
        q = np.cross(s, e1[None])
        y, far = (way[:, None] * q).sum(-1) / det, (e2[None] * q).sum(-1) / det
        return ((x >= 0) & (y >= 0) & (x + y <= 1) & (far > -0.05) & (far < reach)).any(1)
    middle, there = np.array([p[f].mean(0) for f in polygons]), met(p, corner)
    return met(middle, n) & np.array([there[f].all() for f in polygons])
