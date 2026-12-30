"""Closed bodies from rings of points, for hair that hangs down, and the strands of a mask they are made from.

A box is four lines of numbers, one number for every row: the first and the last column across, and how far back
and ahead.
"""
import numpy as np

from hair_pixels import labels
from hair_views import spans
from sheet import blur, opened


def runs(line):
    """The runs of a line of True and False: the first place of each, and the one behind its last."""
    return list(zip(*spans(line)))


# ------------------------------------------------------------------ strands of a mask

class Strand:
    """One strand of a mask: its rows with the first and the last column."""
    def __init__(self, rows, lo, hi):
        self.rows, self.lo, self.hi, self.top, self.end = rows, lo, hi, rows[0], rows[-1]

    def at(self, r):
        return np.interp(r, self.rows, self.lo), np.interp(r, self.rows, self.hi)


def follow(m, start, W, step=1):
    """The run of a mask, row by row from the row `start` on: first and last column for every row, counted from
    the column W; nan where it is over."""
    lo, hi, now, y = np.full(len(m), np.nan), np.full(len(m), np.nan), None, start
    while 0 <= y < len(m):
        r = runs(m[y])
        if now is not None:
            r = [q for q in r if min(q[1], now[1]) > max(q[0], now[0])]
        if not r:
            break
        now = max(r, key=lambda q: (min(q[1], now[1]) - max(q[0], now[0]), q[1] - q[0]) if now else q[1] - q[0])
        lo[y], hi[y] = now[0] - W, now[1] - W
        y += step
    return lo, hi


def strands_of(m, W, u, long=.12, area=.008):
    """The main strand of a mask, then what it leaves: every part long enough as a strand of its own."""
    out, rest, x = [], m, np.arange(m.shape[1])[None]
    for _ in range(7):
        part = rest
        if out:
            lab = labels(rest)
            n = np.bincount(lab.ravel())
            n[0] = 0
            if n.max() < area * u * u:
                break
            part = lab == n.argmax()
            r = np.nonzero(part.any(1))[0]
            if r[-1] - r[0] < long * u:
                rest = rest & ~part
                continue
        if not part.any():
            break
        middle = int(part.sum(1).argmax())
        lo, hi = (np.where(np.isnan(a), b, a) for a, b in zip(follow(part, middle, W), follow(part, middle, W, -1)))
        on, keep = np.nonzero(~np.isnan(lo))[0], np.zeros_like(m)
        keep[on] = (x >= lo[on, None] + W - 1) & (x <= hi[on, None] + W)
        if len(on) >= long * u:
            out.append(Strand(on + .5, lo[on], hi[on]))
        rest = opened(rest & ~keep, .02 * u) if out else rest & ~keep
    return out


# ------------------------------------------------------------------ bodies

def rings_body(rings):
    """A closed body from rings of points, each going the same way round; a ring of one point is a tip."""
    x, first, t = np.concatenate([np.asarray(r, float) for r in rings]), np.cumsum([0] + [len(r) for r in rings]), []
    at = [np.arange(a, b) for a, b in zip(first, first[1:])]
    for a, b in zip(at, at[1:]):
        middle, n = np.concatenate([x[a], x[b]]).mean(0), max(len(a), len(b))
        out = lambda p, q: np.linalg.norm((x[p] + x[q]) / 2 - middle)
        for i in range(n):
            j = (i + 1) % n
            if len(a) == 1:
                t.append((a[0], b[j], b[i]))
            elif len(b) == 1:
                t.append((a[i], a[j], b[0]))
            elif out(a[i], b[j]) > out(a[j], b[i]):     # the edge between them that stands out more
                t += [(a[i], a[j], b[j]), (a[i], b[j], b[i])]
            else:
                t += [(a[i], a[j], b[i]), (a[j], b[j], b[i])]
    for a, way in ((at[0], -1), (at[-1], 1)):
        t += [(a[0], a[i], a[i + 1])[::way] for i in range(1, len(a) - 1)]
    t = np.array(t)
    p = x[t] * (1, -1, 1)
    return x, t if np.einsum("ij,ij->", p[:, 0], np.cross(p[:, 1], p[:, 2])) > 0 else t[:, ::-1]


def ring(xc, rx, zc, rz, y, sides, power=2.4):
    """A ring round (xc, zc) with flat sides ahead, behind, left and right that reach exactly rx and rz."""
    a, q = (np.arange(sides) + .5) * 2 * np.pi / sides, 2 / power
    s, c = np.sin(a), np.cos(a)
    s, c = np.sign(s) * np.abs(s) ** q, np.sign(c) * np.abs(c) ** q
    return np.stack([xc + rx * s / np.abs(s).max(), np.zeros(sides) + y, zc + rz * c / np.abs(c).max()], 1)


def key_rows(rows, lines, tol, most):
    """The rows that keep every line of numbers within tol when the others are left out; no more than `most`."""
    v, keep, todo = np.stack(lines, 1), {0, len(rows) - 1}, [(0, len(rows) - 1)]

    def worst(i, j):
        if j - i < 2:
            return 0, i
        t = ((rows[i + 1:j] - rows[i]) / (rows[j] - rows[i]))[:, None]
        d = np.abs(v[i + 1:j] - (v[i] * (1 - t) + v[j] * t)).max(1)
        return d.max(), i + 1 + int(d.argmax())

    while todo and len(keep) < most:
        w = [worst(*q) for q in todo]
        b = int(np.argmax([d for d, _ in w]))
        if w[b][0] <= tol:
            break
        (i, j), k = todo.pop(b), w[b][1]
        keep.add(k)
        todo += [(i, k), (k, j)]
    return sorted(keep)


def lofted(rows, box, u, tol, sides, most, top="tip", inside=.25, even=.04, shift=0.):
    """A body through the box of every row, down to a tip. top: 'tip' begins with one too, 'in' smaller and
    `inside` further up. even: over how far the box is evened out; shift: every second corner of a ring lies
    lower, the others higher, by up to so much. All in units."""
    rows, lines, R = np.asarray(rows, float), [], []
    for v in box:
        v = np.asarray(v, float)
        w = blur(v[:, None], even * u, 0)[:, 0]
        w[0], w[-1] = v[0], v[-1]
        lines.append(w)
    k, low = key_rows(rows, lines, tol * u, most), np.arange(sides) % 2 == 0
    y = rows[k]

    def loop(r, f=1.):
        a, b, c, d = (np.interp(r, rows, v) for v in lines)
        return ring((a + b) / 2, np.maximum((b - a) / 2, .025 * u) * f,
                    (c + d) / 2, np.maximum((d - c) / 2, .025 * u) * f, r, sides)

    for j in range(len(k)):
        if j == len(k) - 1 or j == 0 and top == "tip":
            a, b, c, d = (v[k[j]] for v in lines)
            R.append([((a + b) / 2, y[j], (c + d) / 2)])
            continue
        if j == 0:
            R.append(loop(np.full(sides, y[0]), .55) - (0, inside * u, 0))
        above = min(shift * u, .3 * (y[j] - y[j - 1])) if j else 0
        below = min(shift * u, .3 * (y[j + 1] - y[j]))
        R.append(loop(y[j] + np.where(low, below, -above)))
    return rings_body(R)


def ramp(v, rows, u, out, reach=1.4, least=.1):
    """A line of numbers that jumps inwards where a strand ends gets there slowly from further up. out: -1 for a
    first column, 1 for a last one; reach: from how far up; least: the smallest jump."""
    v, n, w = v.copy(), len(v), max(2, int(.05 * u))
    d, i, r = np.zeros(n), n - 1, np.arange(n)
    d[w:] = (v[w:] - v[:-w]) * out
    while i > 0:
        j = i
        if d[i] < -least * u:
            while j > 0 and d[j - 1] < -least * u:
                j -= 1
            b = j + int(d[j:i + 1].argmin())
            a = max(b - w, 0)
            t = np.clip((rows - (rows[b] - reach * u)) / (reach * u), 0, 1)
            v[:b + 1] += ((v[b] - v[a]) * t - np.where(r > a, v - v[a], 0))[:b + 1]
        i = j - 1
    return v
