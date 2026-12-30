"""Adjust the numbers of an SDF until its silhouettes match measured outlines."""
import numpy as np


def silhouette_distance(shape, view, p, samples=96):
    """Signed distance (metres) from 2D points to the shape's silhouette.

    A point is on the silhouette when the line of sight through it just touches
    the surface, so the smallest SDF value along that line is zero.
    """
    depth = 2 if view == "front" else 0
    across = 0 if view == "front" else 2
    t = np.linspace(shape.lo[depth], shape.hi[depth], samples)
    q = np.empty((len(p), samples, 3))
    q[..., across], q[..., 1], q[..., depth] = p[:, :1], p[:, 1:], t
    v = shape(q.reshape(-1, 3)).reshape(len(p), samples)
    # Parabola through the best sample and its neighbours
    i = np.clip(v.argmin(1), 1, samples - 2)
    r = np.arange(len(p))
    a, b, c = v[r, i - 1], v[r, i], v[r, i + 1]
    curve = np.maximum(a - 2 * b + c, 1e-12)
    return np.where(v.argmin(1) == i, b - (a - c) ** 2 / (8 * curve), v.min(1))


def least_squares(residual, x0, step, rounds=60, log=None):
    """Levenberg-Marquardt with numeric derivatives."""
    x, r, damping = x0.astype(float), residual(x0), 1e-2
    for n in range(rounds):
        jac = np.stack([(residual(x + d) - residual(x - d)) / (2 * s)
                        for s, d in zip(step, np.diag(step))], 1)
        h, g = jac.T @ jac, jac.T @ r
        before = r @ r
        for _ in range(12):
            trial = x - np.linalg.solve(h + damping * np.diag(np.diag(h) + 1e-9), g)
            rt = residual(trial)
            if rt @ rt < before:
                x, r, damping = trial, rt, max(damping / 4, 1e-9)
                break
            damping *= 4
        else:
            break
        if log:
            log(n, r)
        if before - r @ r < 1e-6 * before:
            break
    return x, r
