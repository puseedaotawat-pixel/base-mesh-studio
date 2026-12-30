"""Measure the bald head's outline in the character's picture (front and side view).

Positions are pixels of the common frame (subject.py): x right, y down, a pixel
covers [i, i + 1]. Each view gives points of these kinds:
  fit   measured, the skull form should pass through them
  skip  measured, but belongs to a later stage (brow dip, nose, mouth)
  guess not visible in the picture (behind the neck, the face without its nose)
"""
import numpy as np

import subject
from subject import FLOOR, FRONT_X, SCALE, SIDE_Z, extra, front, side

FRONT_COLUMNS, SIDE_COLUMNS = (150, 460), (540, 800)
# Rows where the ears hide the silhouette: follow the drawn cheek line instead
EAR_ROWS = range(*extra("ear_rows", (round(front("ear_top")[1]) - 3, round(front("ear_bottom")[1]) + 5)))
EAR_SEEN = range(*extra("ear_seen", (round(front("ear_top")[1]) + 3, round(front("ear_bottom")[1]) - 1)))
# Side profile: brow dip and nose are sculpted in stage 3
FACE_ROWS = tuple(extra("face_rows", (round(side("nose_bridge")[1]) - 19, round(side("mouth_middle")[1]) - 8)))
NOSE_COLUMN = side("nose_tip")[0] - 32      # the face is in front of this


def _ear_side():
    """The ear's outline in the side view, moved to the heights of the front view
    where the two drawings disagree."""
    p = extra("ear_side")
    if p is not None:
        p = subject.to_frame("side", p)
    else:                       # an oval through the four marks
        t, o, b, f = (side(k) for k in ("ear_top", "ear_outer", "ear_bottom", "ear_front"))
        mid = np.array([(o[0] + f[0]) / 2, (t[1] + b[1]) / 2])
        a = np.radians(np.arange(-30, 270, 25))
        p = np.stack([mid[0] + np.cos(a) * np.where(np.cos(a) > 0, f[0] - mid[0], mid[0] - o[0]),
                      mid[1] - np.sin(a) * np.where(np.sin(a) > 0, mid[1] - t[1], b[1] - mid[1])], 1)
    rows = [(side(k)[1], front(k)[1]) for k in ("ear_top", "ear_bottom")]
    if max(abs(a - b) for a, b in rows) > 3:
        (s0, f0), (s1, f1) = rows
        p = np.stack([p[:, 0], f0 + (p[:, 1] - s0) * (f1 - f0) / (s1 - s0)], 1)
    return p


EAR_SIDE = _ear_side()


def ignored(row):
    """Rows of the side view where something else covers the profile: beside the
    eye, the lashes of the far one reach across it."""
    y = subject.from_frame("side", (0, row))[1]
    eye = [subject.from_frame("side", side(k))[1] for k in ("eye_top", "nose_bridge")]
    return any(a <= y <= b for a, b in extra("ignore_side_rows", [eye]))


def measure(image):
    a = image.astype(int)
    background = np.median(a[:60].reshape(-1, 3), axis=0)
    far = np.abs(a - background).max(2)
    # Halfway between the background and the skin
    skin = far[100:180, int(FRONT_X) - 40:int(FRONT_X) + 40]
    solid = far > extra("threshold", np.median(skin) / 2)
    dark = a.sum(2)

    def row(y, lo, hi):
        x = np.nonzero(solid[y, lo:hi])[0] + lo
        return x.min(), x.max() + 1

    def top(x):
        return np.argmax(solid[40:, x]) + 40

    def bottom(x):  # first background below the middle of the face
        return np.argmax(~solid[250:, x]) + 250

    half_at = lambda y: (lambda r: (r[1] - r[0]) / 2)(row(y, *FRONT_COLUMNS))
    neck = min(half_at(y) for y in range(subject.CHIN, 325 if subject.RESAMPLED else 304))
    # The jaw is outline only down to where it meets the neck
    front_end = extra("front_end") or next(y for y in range(EAR_ROWS[-1] + 1, subject.CHIN)
                                           if half_at(y) < neck + 2)
    jaw = extra("jaw_columns", (int(neck) + 4, 55))
    backs = {y: row(y, *SIDE_COLUMNS)[0] for y in range(230, subject.CHIN)}
    nape = extra("nape_row") or next(y for y in backs if backs[y] > max(backs.values()) - 4)
    nape_x = extra("nape_column", backs.get(nape))
    neck_front = min(row(y, *SIDE_COLUMNS)[1] for y in range(subject.CHIN + 5, 322)) if not extra("under_jaw") else 0
    under = extra("under_jaw")
    if not under:       # from the corner between jaw and neck to the chin
        first, last = int(neck_front) + 1, int(side("chin")[0])
        steep = [x for x in range(first, first + 20) if abs(bottom(x) - bottom(x + 1)) > 1]
        under = (max(steep, default=first) + 1, last)

    outer_front, outer_side = [], []
    guide_rows = extra("cheek") and [r for r, _ in extra("cheek")]
    if guide_rows:
        guide_at = lambda y: np.interp(y, guide_rows, [c for _, c in extra("cheek")])
        reach = 2
    else:       # a straight line between the visible ends, corrected by the drawing
        ends = [EAR_ROWS[0] - 1, EAR_ROWS[-1] + 1]
        cols = [row(y, *FRONT_COLUMNS)[0] for y in ends]
        guide_at = lambda y: np.interp(y, ends, cols)
        reach = 4
    # Front, folded onto one half: the drawing is symmetric within a pixel
    for y in range(90, front_end):
        if y in EAR_ROWS:
            guide = round(guide_at(y))
            mirror = round(2 * FRONT_X - 1 - guide)
            left = guide - reach + np.argmin(dark[y, guide - reach:guide + reach + 1])
            right = mirror - reach + np.argmin(dark[y, mirror - reach:mirror + reach + 1])
            # Line centre to outer edge, as measured where both are visible
            half = (right - left + 1) / 2 + 0.5
        else:
            half = half_at(y)
        outer_front.append((half, y + 0.5, "fit"))
    for d in range(0, 55):
        outer_front.append((d + 0.5, (top(303 - d) + top(303 + d)) / 2, "fit"))
    for d in range(*jaw):
        outer_front.append((d + 0.5, (bottom(303 - d) + bottom(303 + d)) / 2, "fit"))
    if extra("trace_jaw", True):
        # In front of the neck the jaw is a drawn line down to the chin
        for d in range(0, int(neck) + 1):
            y = np.interp(d, (0, neck + 2), (front("chin")[1], front_end)) - 4
            found = [int(y) + np.argmin(dark[int(y):int(y) + 9, x]) + 0.5 for x in (303 - d, 303 + d)]
            if abs(found[0] - found[1]) < 4:
                outer_front.append((d + 0.5, sum(found) / 2, "fit"))

    for y in range(95, 294):
        b, f = row(y, *SIDE_COLUMNS)
        if y < nape:
            outer_side.append((b, y + 0.5, "fit"))
        if not ignored(y + 0.5):
            outer_side.append((f, y + 0.5, "skip" if FACE_ROWS[0] <= y < FACE_ROWS[1] else "fit"))
    for x in range(605, 730):
        outer_side.append((x + 0.5, top(x), "fit"))
    for x in range(*under):
        outer_side.append((x + 0.5, bottom(x), "fit"))
    # Under the skull, behind the neck: a straight line between the visible ends
    y1 = bottom(under[0])
    for x in range(int(nape_x) + 2, under[0], 2):
        outer_side.append((x, np.interp(x, (nape_x, under[0]), (nape, y1)), "guess"))
    # The face without its nose: straight from the forehead to the upper lip
    r0, r1 = FACE_ROWS[0] - 1, FACE_ROWS[1]
    for y in range(*FACE_ROWS, 2):
        outer_side.append((np.interp(y, (r0, r1), (row(r0, *SIDE_COLUMNS)[1], row(r1, *SIDE_COLUMNS)[1])),
                           y + 0.5, "guess"))
    for name, points in (("front", outer_front), ("side", outer_side)):
        p = np.array([q[:2] for q in points if q[2] != "guess"], float)
        gap = np.linalg.norm(p[:, None] - p[None], axis=2)
        np.fill_diagonal(gap, np.inf)
        if gap.min(1).max() > 3:   # a misread pixel sits away from the others
            raise ValueError(f"{name} outline has a stray point at {p[gap.min(1).argmax()]}")
    return {"front": outer_front, "side": outer_side}


def measure_head(image):
    """The whole head's silhouette, ears and nose included."""
    skull = measure(image)
    a = image.astype(int)
    far = np.abs(a - np.median(a[:60].reshape(-1, 3), axis=0)).max(2)
    solid = far > extra("threshold", np.median(far[100:180, 263:343]) / 2)
    front = [p for p in skull["front"] if not EAR_ROWS[0] <= p[1] - 0.5 <= EAR_ROWS[-1]]
    for y in EAR_SEEN:
        x = np.nonzero(solid[y, slice(*FRONT_COLUMNS)])[0] + FRONT_COLUMNS[0]
        front.append(((x.max() + 1 - x.min()) / 2, y + 0.5, "ear"))
    side = [(x, y, {"skip": "nose"}.get(k, k)) for x, y, k in skull["side"]
            if not (k == "guess" and x > NOSE_COLUMN)]
    return {"front": front, "side": side}


def arrays(points, *kinds):
    return np.array([p[:2] for p in points if p[2] in kinds], float)


def assumed_surface(points, rows=None, front_power=1.8, back_power=2.3):
    """3D points (metres) for the surface between the outlines.

    Two outlines say nothing about the form between them: a groove down the
    middle of the face is invisible in both. So assume each level is an oval
    through its measured left, right, front and back. Power 2 is an ellipse, more
    is squarer; 1.8 in front puts the outer eye corner where the side view has it.
    """
    def edge(view, keep):
        p = np.array([q[:2] for q in points[view] if q[2] != "skip" and keep(q)])
        p = p[p[:, 1].argsort()]
        return lambda y: np.interp(y, p[:, 1], p[:, 0])
    # Row samples only (x.5 rows); the column samples run along the top and chin
    is_row = lambda q: q[1] % 1 == 0.5
    if rows is None:
        rows = range(92, int(max(q[1] for q in points["front"] if is_row(q) and q[0] > 30)) - 5, 10)
    width = edge("front", lambda q: is_row(q) and q[1] > 90 and q[0] > 30)
    back = edge("side", lambda q: is_row(q) and q[0] < 660)
    front = edge("side", lambda q: is_row(q) and q[0] > 700)
    # Below the nape the head's back is the guessed line under the skull
    nape = max(q[1] for q in points["side"] if is_row(q) and q[0] < 660 and q[2] == "fit")
    under = np.array([q[:2] for q in points["side"] if q[2] == "guess" and q[0] < NOSE_COLUMN - 20])
    out = []
    for y in rows:
        w, b, f = width(y), back(y), front(y)
        if y > nape + 1:
            b = np.interp(y, under[:, 1], under[:, 0])
        for angle in np.radians(np.arange(0, 181, 15)):
            s, c = np.sin(angle), np.cos(angle)
            power = front_power if c > 0 else back_power
            out.append((w * s ** (2 / power) * SCALE, (FLOOR - y) * SCALE,
                        ((b + f) / 2 + (f - b) / 2 * np.sign(c) * abs(c) ** (2 / power)
                         - SIDE_Z) * SCALE))
    return np.array(out)


def to_metres(view, p):
    """Pixels -> (horizontal, height): x for the front view, z for the side view."""
    middle = 0 if view == "front" else SIDE_Z   # front points are already folded
    return np.stack([(p[:, 0] - middle) * SCALE, (FLOOR - p[:, 1]) * SCALE], 1)
