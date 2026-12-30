"""Signed distance fields: a shape is a function point -> distance (negative inside).

Units are metres, Y up, the model faces +Z. Every shape also carries a bounding
box (lo, hi) that is guaranteed to contain its surface; the mesher uses it.
"""
import numpy as np


class SDF:
    def __init__(self, fn, lo, hi):
        self.fn = fn
        self.lo = np.asarray(lo, float)
        self.hi = np.asarray(hi, float)

    def __call__(self, p):
        return self.fn(np.asarray(p, float))

    def gradient(self, p, eps=1e-6):
        """Central differences. Its direction is the outward surface normal."""
        g = np.empty_like(p)
        for a in range(3):
            d = np.zeros(3)
            d[a] = eps
            g[:, a] = (self(p + d) - self(p - d)) / (2 * eps)
        return g

    # --- transforms -------------------------------------------------------
    def translate(self, x=0.0, y=0.0, z=0.0):
        t = np.array([x, y, z], float)
        return SDF(lambda p: self(p - t), self.lo + t, self.hi + t)

    def rotate(self, x=0.0, y=0.0, z=0.0):
        """Degrees about the origin, applied X first, then Y, then Z."""
        r = rotation(x, y, z)
        corners = _corners(self.lo, self.hi) @ r.T
        # p @ r is the inverse rotation of row vectors
        return SDF(lambda p: self(p @ r), corners.min(0), corners.max(0))

    def scale(self, x, y=None, z=None):
        """Uniform with one number, per axis with three.

        Per-axis scaling keeps the surface exact, but the values away from it
        become a lower bound of the distance, so blends there come out uneven.
        """
        s = np.array([x, x if y is None else y, x if z is None else z], float)
        if (s <= 0).any():
            raise ValueError("scale must be positive")
        return SDF(lambda p: self(p / s) * s.min(), self.lo * s, self.hi * s)


def rotation(x, y, z):
    rx, ry, rz = np.radians([x, y, z])
    cx, sx, cy, sy, cz, sz = (f(a) for a in (rx, ry, rz) for f in (np.cos, np.sin))
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def _corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0])
                     for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


# --- primitives, centred on the origin -------------------------------------
def sphere(r):
    return SDF(lambda p: np.linalg.norm(p, axis=1) - r, [-r] * 3, [r] * 3)


def ellipsoid(rx, ry, rz):
    """Exact surface; the distance elsewhere is a close approximation."""
    r = np.array([rx, ry, rz], float)

    def fn(p):
        k0 = np.linalg.norm(p / r, axis=1)
        k1 = np.linalg.norm(p / r**2, axis=1)
        # The centre is 0/0: use the depth there, the smallest radius
        safe = np.where(k1 > 1e-12, k1, 1.0)
        return np.where(k1 > 1e-12, k0 * (k0 - 1) / safe, -r.min())
    return SDF(fn, -r, r)


def box(x, y, z, radius=0.0):
    """Full side lengths, rounding included. radius=0 gives sharp edges."""
    half = np.array([x, y, z], float) / 2
    if not 0 <= radius <= half.min():
        raise ValueError("radius must be between 0 and half the shortest side")

    def fn(p):
        q = np.abs(p) - (half - radius)
        return (np.linalg.norm(np.maximum(q, 0), axis=1)
                + np.minimum(q.max(axis=1), 0) - radius)
    return SDF(fn, -half, half)


def disc(half, ry, rz):
    """An oval plate facing X with a fully round rim, 2 * half thick."""
    r = np.array([ry - half, rz - half], float)
    if (r <= 0).any():
        raise ValueError("plate must be wider than it is thick")

    def fn(p):
        q = p[:, 1:]
        k0, k1 = np.linalg.norm(q / r, axis=1), np.linalg.norm(q / r**2, axis=1)
        flat = np.where(k1 > 1e-12, k0 * (k0 - 1) / np.maximum(k1, 1e-12), -r.min())
        return np.hypot(np.maximum(flat, 0), p[:, 0]) - half
    size = np.array([half, ry, rz])
    return SDF(fn, -size, size)


def capsule(a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    length2 = max(ab @ ab, 1e-18)

    def fn(p):
        t = np.clip((p - a) @ ab / length2, 0, 1)
        return np.linalg.norm(p - a - t[:, None] * ab, axis=1) - r
    return SDF(fn, np.minimum(a, b) - r, np.maximum(a, b) + r)


# --- combining -------------------------------------------------------------
def _smin(a, b, k):
    """Smooth minimum: only changes values where |a - b| < k, by k/4 at most."""
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k / 4


def union(*shapes):
    return SDF(lambda p: np.min([s(p) for s in shapes], axis=0),
               np.min([s.lo for s in shapes], axis=0),
               np.max([s.hi for s in shapes], axis=0))


def smooth_union(a, b, k):
    """k (metres) is the width of the blend."""
    # The blend can bulge past both shapes. k/4 covers fields with slope 1;
    # k leaves room for ellipsoids and per-axis scaling (the mesher re-checks).
    return SDF(lambda p: _smin(a(p), b(p), k),
               np.minimum(a.lo, b.lo) - k, np.maximum(a.hi, b.hi) + k)


def smooth_subtract(a, b, k):
    """Carve b out of a, rounding the rim over a width of k (metres)."""
    return SDF(lambda p: -_smin(-a(p), b(p), k), a.lo, a.hi)


def displace(shape, amount, reach):
    """Push the surface outwards by amount(p) metres (negative = inwards).

    Meant for shallow, gentle relief: `reach` is the largest push used, and the
    push must change slowly or the values stop being distances.
    """
    return SDF(lambda p: shape(p) - amount(p), shape.lo - reach, shape.hi + reach)


def mirror_x(shape):
    """The +X half and its mirror image. The shape must stay clear of x = 0."""
    if shape.lo[0] <= 0:
        raise ValueError("shape crosses the middle")
    return SDF(lambda p: shape(np.abs(p) * (1, 0, 0) + p * (0, 1, 1)),
               shape.hi * (-1, 1, 1) * (1, 0, 0) + shape.lo * (0, 1, 1), shape.hi)
