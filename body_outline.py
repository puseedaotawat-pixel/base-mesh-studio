"""Measure the body's outline in the character's picture (front and side view).

Everything returned is in pixels of the common frame (subject.py). Curves are
arrays with one row per measured picture row (or column, for the arms):

  torso  row, half width                      neck .. crotch, arms left out
  leg    row, inner edge, outer edge          crotch .. sole, mean of both legs
  arm    offset from the middle, top, bottom  shoulder .. fingertip, mean of both
  depth  row, back, front                     neck .. crotch, side view
  shank  row, back, front                     crotch .. sole, the near leg only
"""
import numpy as np

import subject
from subject import DATA, FRONT_X, OUT, front, side

_views, _marks = DATA["views"], DATA["points"]


def _solid(view):
    """The view's own part of the picture (side view turned to face right) as
    brightness, figure mask and the picture column of its first column."""
    a = np.load(OUT / f"{view}.npy").astype(int)
    background = np.median(a[:8].reshape(-1, 3), 0)
    left, _, right, _ = _views[view]["measure"]["box"]
    left, right = max(int(left) - 4, 0), min(int(right) + 5, a.shape[1])
    a = a[:, left:right]
    far = np.abs(a - background).max(2)
    x, y = _marks["crown"]["middle" if view == "front" else "side"]
    skin = np.median(far[int(y) + 10:int(y) + 40, int(x) - left - 8:int(x) - left + 8])
    return a.sum(2), far > subject.extra("threshold", skin / 2), left


def _runs(line):
    """Start and end (exclusive) of every stretch of True."""
    d = np.diff(np.concatenate([[0], line.astype(int), [0]]))
    return np.stack([np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]], 1)


def smooth(curve, sigma=1.5):
    """Take the pixel steps out of every column but the first; ends stay put."""
    r = int(4 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    out = curve.copy()
    for i in range(1, curve.shape[1]):
        v = curve[:, i]
        # Mirror through the end points, so slopes survive
        v = np.concatenate([2 * v[0] - v[r:0:-1], v, 2 * v[-1] - v[-2:-r - 2:-1]])
        out[:, i] = np.convolve(v, k / k.sum(), "valid")
    return out


def measure_front():
    _, solid, left = _solid("front")
    zero = _views["front"]["zero"] - left
    at = lambda key, slot: np.array(_marks[key][slot]) - (left, 0)
    neck, crotch = _marks["neck"]["middle"][1], _marks["crotch"]["middle"][1]
    sole = _marks["sole"]["middle"][1]
    armpit = (at("armpit", "left")[1] + at("armpit", "right")[1]) / 2
    torso, leg, arm = [], [], []
    for y in range(int(neck) - 3, int(np.ceil(sole)) + 1):
        runs = _runs(solid[min(y, len(solid) - 1)])
        runs = runs[runs[:, 1] - runs[:, 0] > 2]
        if y < crotch - 1:
            mid = runs[(runs[:, 0] < zero) & (runs[:, 1] > zero)]
            if len(mid):
                torso.append((y + 0.5, (mid[0, 1] - mid[0, 0]) / 2))
        if y > crotch + 1:
            l, r = runs[runs[:, 1] <= zero + 1], runs[runs[:, 0] >= zero - 1]
            if len(l) and len(r):
                l, r = l[np.argmax(l[:, 1] - l[:, 0])], r[np.argmax(r[:, 1] - r[:, 0])]
                leg.append((y + 0.5, (r[0] - l[1]) / 2, (r[1] - l[0]) / 2))
    shoulder = (at("shoulder", "right")[0] - at("shoulder", "left")[0]) / 2
    tip = (at("fingertip", "right")[0] - at("fingertip", "left")[0]) / 2
    # Arms: columns, from the armpit's side outwards
    for d in np.arange(np.floor(shoulder), np.ceil(tip)) + 0.5:
        found = []
        for c in (zero - d, zero + d):
            c = int(np.clip(np.floor(c), 0, solid.shape[1] - 1))
            above = int(neck)       # the head may reach out over the arms
            runs = _runs(solid[above:int(armpit + 0.2 * (crotch - armpit)), c]) + above
            if len(runs):
                found.append((runs[0, 0], runs[-1, 1]))
        if len(found) == 2:
            arm.append((d, *np.mean(found, 0)))
    k = (subject.CHIN - subject.CROWN) / (_marks["chin"]["middle"][1] - _marks["crown"]["middle"][1])
    row = lambda y: subject.to_frame("front", np.stack([0 * y, y], -1))[..., 1]
    torso, leg, arm = (np.array(v, float) for v in (torso, leg, arm))
    torso = np.stack([row(torso[:, 0]), torso[:, 1] * k], 1)
    leg = np.stack([row(leg[:, 0]), leg[:, 1] * k, leg[:, 2] * k], 1)
    arm = np.stack([arm[:, 0] * k, row(arm[:, 1]), row(arm[:, 2])], 1)
    return torso, leg, arm


def _near_leg(dark, start, stop, edge, rear):
    """Where the drawing shows the far leg in front of the near one: the drawn
    line between them, one column per row, followed down from the crotch mark."""
    y0, x0 = int(start[1]) + 2, start[0]
    width = 45
    rows = np.arange(y0, int(stop))
    local = dark - (np.roll(dark, 4, 1) + np.roll(dark, -4, 1)) / 2     # < 0 on a line
    cost, steps = np.full((len(rows), width), 1e9), np.zeros((len(rows), width), int)
    column = lambda i: edge[rows[i]] - 2 - np.arange(width)             # inwards from the edge
    for i, y in enumerate(rows):
        c = column(i)
        here = np.clip(local[y, np.clip(c, 0, dark.shape[1] - 1)], -90, 30).astype(float)
        here[c < rear[y] + 0.55 * (edge[y] - rear[y])] = 200      # the calf's own outline
        if i == 0:
            cost[0] = here + 30 * np.abs(c - x0)
            continue
        before = column(i - 1)
        move = np.abs(c[:, None] - before[None])
        total = cost[i - 1][None] + np.where(move <= 4, move * 6.0, 1e6)
        steps[i] = total.argmin(1)
        cost[i] = here + total.min(1)
    j, out = int(cost[-1].argmin()), []
    for i in range(len(rows) - 1, -1, -1):
        out.append((rows[i] + 0.5, column(i)[j] + 0.5))
        j = steps[i][j]
    return np.array(out[::-1], float)


def measure_side(hand_rows):
    """hand_rows: rows (common frame) where the hand can cover the body's outline."""
    dark, solid, left = _solid("side")
    wide = solid.shape[1]
    facing = _views["side"].get("facing", 1)
    if facing < 0:
        dark, solid = dark[:, ::-1], solid[:, ::-1]
    # Turned column <-> the picture's column
    turn = lambda x: np.asarray(x, float) - left if facing > 0 else wide - (np.asarray(x, float) - left)
    frame = lambda x, y: subject.to_frame("side", np.stack([(x if facing > 0 else wide - x) + left, y], -1))
    mark = lambda key: np.array([turn(_marks[key]["side"][0]), _marks[key]["side"][1]])
    neck, crotch, sole = mark("neck")[1], mark("crotch"), mark("sole")[1]

    rows = np.arange(int(neck) - 3, int(np.ceil(sole)) + 1)
    back, ahead = [], []
    for y in rows:
        x = np.nonzero(solid[min(y, len(solid) - 1)])[0]
        if not len(x):          # just past the drawn sole
            x = np.array([back[-1], ahead[-1] - 1])
        back.append(x[0]), ahead.append(x[-1] + 1)
    back, ahead = np.array(back), np.array(ahead)
    curve = np.stack([rows + 0.5, back, ahead], 1).astype(float)
    b, f = frame(curve[:, 1], curve[:, 0]), frame(curve[:, 2], curve[:, 0])
    curve = np.stack([b[:, 1], b[:, 0], f[:, 0]], 1)
    cut = frame(np.zeros(1), crotch[1:2])[0, 1]
    depth, shank = curve[curve[:, 0] <= cut].copy(), curve[curve[:, 0] > cut].copy()

    # The hand, seen end on, may stick out behind the back or before the chest
    lo, hi = hand_rows[0] - 4, hand_rows[1] + 4
    hidden = (depth[:, 0] > lo) & (depth[:, 0] < hi)
    for i in (1, 2):
        y, v = depth[:, 0], depth[:, i]
        keep = ~hidden & (y > lo - 25) & (y < hi + 25)
        guess = np.polyval(np.polyfit(y[keep] - lo, v[keep], 3), y - lo)
        # A hand's edge is a jump; the body's own outline has none
        if (np.abs(np.diff(v))[hidden[1:]] > 5).any():
            depth[hidden, i] = guess[hidden]

    # The near leg alone, if the drawing shows the far one in front of it
    line = None
    edge, rear = np.zeros((2, rows[-1] + 1), int)
    edge[rows], rear[rows] = ahead, back
    if edge[int(crotch[1])] - crotch[0] > 5:
        stop = mark("toe")[1] - 0.25 * (sole - mark("ankle")[1])
        line = _near_leg(dark, crotch, stop, edge, rear)
        line = frame(line[:, 1], line[:, 0])[:, ::-1]           # row, column
        near = np.interp(shank[:, 0], line[:, 0], line[:, 1])
        seen = shank[:, 0] <= line[-1, 0]
        shank[seen, 2] = np.minimum(shank[seen, 2], near[seen])
    return depth, shank, line


def measure():
    torso, leg, arm = measure_front()
    wrist = front("wrist")[0]
    hand = arm[arm[:, 0] > wrist]
    depth, shank, line = measure_side((hand[:, 1].min(), hand[:, 2].max()))
    return {"torso": smooth(torso), "leg": smooth(leg), "arm": smooth(arm),
            "depth": smooth(depth), "shank": smooth(shank), "line": line}
