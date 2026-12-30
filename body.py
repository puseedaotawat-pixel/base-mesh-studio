"""Build the body under the head: stacked oval slices, joined into one skin.

    python body.py --character <id>        (after make_head.py)

Every slice takes its width from the front view and its depth from the side
view (body_outline.py). Where slices are needed is worked out from how much the
outline bends. Writes out/<id>/body.npz (points, faces, regions, neck ring) and
body.obj; the neck is left open for the head (20 points).

Not visible in the pictures, so estimated: the depth of the arms, the width of
the hands and the fingers. characters/<id>/body.json may set: hand_width (share
of the hand's length), rings {torso, leg, arm} (number of free slices).
"""
import json
import sys

import numpy as np

import body_outline
import character
import checks
import form
import subject
from join import crossings
from subject import FLOOR, FRONT_X, NAME, OUT, SCALE as S, SIDE_Z, front, side

_file = character.CHARACTERS / NAME / "body.json"
EXTRA = json.loads(_file.read_text("utf8")) if _file.exists() else {}
RINGS = {"torso": 8, "leg": 8, "arm": 3, **EXTRA.get("rings", {})}
N, LEG_N, ARM_N = 20, 12, 8         # points round the torso, a leg, an arm
ARMHOLE = (4, 5, 6)                 # torso columns the arm grows out of (5 = side)
# Half the armhole's depth in arm thicknesses: at its top and bottom, in its middle
HOLE = (0.55, 0.9)
# Slices where the shoulder bends, as shares of the way from the armhole to the
# first whole arm slice: with the arm down, these make the round of the shoulder
SHOULDER = (0.25, 0.5, 0.75)
START = 0.85        # how far outside the joint that slice is, in half arm thicknesses
UNDER = 0.3         # how much closer to the arm the slices lie under it
# The points before and behind the crotch: shares of the way to the belly (the
# buttocks), and down from the lowest whole slice
UNDERSIDE = (0.65, 0.4)
# Fingers from the index to the little one, shares of the hand: how far the gaps
# beside them start (5), how far they reach, and their share of the palm's width
GAPS = (0.50, 0.545, 0.55, 0.52, 0.465)
REACH = (0.93, 1.0, 0.94, 0.79)
BREADTH = (0.26, 0.26, 0.25, 0.23)
ROW = 0.97
# A finger's section in widths, from the web over the back of the finger: (to the
# side, down). Its back and sides meet at less than 50 degrees, so they shade round
FINGER = ((.42, .18), (0, 0), (-.42, .18), (-.5, .40), (0, .75), (.5, .40))


class Skin:
    """Points in frame pixels: x from the middle, row, side-view column."""
    def __init__(self):
        self.p, self.faces, self.part = [], [], []
        self.shoulders = set()      # faces between the armholes and the arms
        self.hem = {}           # the corners on the hem of the shorts: their level
        self.worn = None            # {face: region} where form.py cut the garment's edges

    def ring(self, points):
        self.p += [tuple(map(float, q)) for q in points]
        return list(range(len(self.p) - len(points), len(self.p)))

    def loft(self, a, b, part, skip=()):
        """Quads between two rings, a above (or inside of) b; both run from the
        front over +x to the back."""
        for i in range(len(a)):
            j = (i + 1) % len(a)
            if i not in skip:
                self.faces.append([a[i], b[i], b[j], a[j]])
                self.part.append(part)

    def cap(self, ring, tip, part):
        t = self.ring([tip])[0]
        for i, a in enumerate(ring):
            self.faces.append([a, t, ring[(i + 1) % len(ring)]])
            self.part.append(part)


def bend(v, e):
    return np.sign(v) * np.abs(v) ** (2 / e)


def slice_(row, x0, x1, back, ahead, n, first=0.0, power=2.0, turn=None):
    """An oval level slice; its first point is `first` degrees from the front.
    turn: other degrees for the points instead of even ones."""
    a = np.radians(first + 360 * np.arange(n) / n if turn is None else turn)
    return np.stack([(x0 + x1) / 2 + (x1 - x0) / 2 * bend(np.sin(a), power), np.full(n, row),
                     (back + ahead) / 2 + (ahead - back) / 2 * bend(np.cos(a), power)], 1)


def curve(c, *columns):
    return lambda y: np.stack([np.interp(y, c[:, 0], c[:, i]) for i in columns], -1)


def place(values, must, count):
    """Positions of slices: the `must` ones and `count` more, where straight
    lines between slices leave the measured curves the most."""
    chosen = sorted(must)
    span = (chosen[-1] - chosen[0]) / (len(chosen) + count)
    for _ in range(count):
        t = np.arange(chosen[0], chosen[-1], 0.5)
        v = values(t)
        line = np.stack([np.interp(t, chosen, values(np.array(chosen))[:, i])
                         for i in range(v.shape[1])], 1)
        miss = np.abs(v - line).max(1)
        gap = np.abs(t[:, None] - np.array(chosen)).min(1)
        miss[gap < 0.35 * span] = 0
        if miss.max() < 0.3:
            break
        chosen = sorted([*chosen, float(t[miss.argmax()])])
    # Let the free ones slide to where they help most
    for _ in range(4):
        for c in [c for c in chosen if c not in must]:
            i = chosen.index(c)
            lo, hi = chosen[i - 1], chosen[i + 1]
            best = None
            for x in np.linspace(lo, hi, 26)[1:-1]:
                if min(x - lo, hi - x) < min(0.35 * span, 0.4 * (hi - lo)):
                    continue
                t = np.arange(lo, hi, 0.5)
                knots = [lo, x, hi]
                k = values(np.array(knots))
                v = values(t)
                e = sum(((np.interp(t, knots, k[:, j]) - v[:, j]) ** 2).sum() for j in range(v.shape[1]))
                if best is None or e < best[0]:
                    best = e, float(x)
            chosen[i] = best[1]
    return chosen


def build(m, root=0.66):
    """root: how far along the thumb its first slice sits."""
    skin = Skin()
    width, depth = curve(m["torso"], 1), curve(m["depth"], 1, 2)
    leg, shank, arm = curve(m["leg"], 1, 2), curve(m["shank"], 1, 2), curve(m["arm"], 1, 2)
    neck, crotch = front("neck")[1], front("crotch")[1]
    shoulder, armpit = front("shoulder"), front("armpit")
    top_x = 0.8 * shoulder[0]

    # ---- torso: neck, three slices round the armhole, chest to hips
    rows = m["torso"]
    a_row = rows[np.nonzero(rows[:, 1] >= top_x)[0][0], 0]
    a_row = max(a_row, arm(np.array([1.15 * shoulder[0]]))[0, 0]) + 1
    c_row = armpit[1]
    b_row = (a_row + c_row) / 2
    flat = np.interp(c_row + 2, rows[:, 0], rows[:, 1])
    hole = np.array([[a_row, top_x], [b_row, 0.93 * shoulder[0]], [c_row, min(armpit[0], flat)]])

    def torso(y):
        w = np.where(y < c_row, np.where(y < a_row, np.minimum(width(y)[..., 0], top_x),
                                         np.interp(y, hole[:, 0], hole[:, 1])), width(y)[..., 0])
        return np.concatenate([w[..., None], depth(y)], -1)
    last = crotch - 0.17 * (crotch - front("waist")[1])
    upper = place(torso, [neck, a_row], 2)
    # The slice above the armhole stays well inside it, or the shoulder gets a hard edge
    inside = rows[np.nonzero(rows[:, 1] >= 0.7 * top_x)[0][0], 0]
    if len(upper) > 2 and upper[-2] > inside:
        upper[-2] = inside
        upper[1:-2] = [min(y, (neck + inside) / 2) for y in upper[1:-2]]
    # Slices at the chest's own forms, if the character names them (form.py)
    chest = [subject.to_frame("front", (0, v))[1] for v in EXTRA.get("rows", [])] or [front("chest")[1]]
    lower = place(torso, [c_row, *chest, front("waist")[1], last], RINGS["torso"] - 2)
    levels = [*upper, b_row, *lower]
    p, q, r = ARMHOLE
    at = levels.index(a_row)
    z_arm = side("shoulder")[0]
    size = lambda x: (arm(np.array([x]))[0, 1] - arm(np.array([x]))[0, 0]) / 2
    thick = 1.06 * size(1.2 * shoulder[0])
    rings = []
    for i, y in enumerate(levels):
        w, b, f = torso(np.array(y))
        power = 2.0 if y < a_row else 2.15
        # The armhole is as deep as the arm is thick, so that chest and back run
        # straight into it; the slices next to it follow halfway
        reach = thick * HOLE[1 if i == at + 1 else 0]
        there = [np.degrees(np.arccos(np.clip(bend((z - (b + f) / 2) / ((f - b) / 2), 4 / power), -1, 1)))
                 for z in (z_arm + reach, z_arm - reach)]
        follow = {-1: 0.5, 0: 1, 1: 1, 2: 1, 3: 0.5}.get(i - at, 0)
        even = 180 * np.array([0, p, q, r, N / 2]) / (N / 2)
        want = [0, np.clip(there[0], 40, 82), 90, np.clip(there[1], 98, 140), 180]
        half = np.interp(180 * np.arange(N // 2 + 1) / (N // 2), even, even + follow * (want - even))
        rings.append(skin.ring(slice_(y, -w, w, b, f, N, power=power, turn=[*half, *(360 - half[-2:0:-1])])))
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        skin.loft(a, b, "torso", skip={p, q, N - q - 1, N - p - 1} if at <= i < at + 2 else ())
    A, B, C = rings[at:at + 3]

    # ---- arms: upright slices along x, front-up first
    elbow, wrist, tip = (front(k)[0] for k in ("elbow", "wrist", "fingertip"))
    # The shoulder's joint line has to clear the chest beside it. The Studio bends
    # the skin over about 0.6 of the arm's thickness to each side of that line
    beside = armpit[1] + 0.35 * (front("waist")[1] - armpit[1])
    joint = max(shoulder[0], max(x for x, y, _ in skin.p if y < beside) + 1.5)
    start = joint + START * size(joint + 0.6 * size(joint))
    step = 1.1 * size(elbow)
    stops = place(arm, [start, elbow - step, elbow, elbow + step, wrist], RINGS["arm"])
    length = tip - wrist
    half_hand = EXTRA.get("hand_width", 0.5) * length / 2
    # The palm's lower edge without the thumb: straight from the wrist past it
    past = wrist + 0.7 * length
    lower_edge = lambda x: np.minimum(arm(x)[:, 1], np.interp(x, (wrist, past), arm(np.array([wrist, past]))[:, 1]))
    x = np.linspace(wrist + 0.15 * length, past, 80)
    hang = arm(x)[:, 1] - lower_edge(x)
    thumb = x[np.nonzero(hang > 0.6 * hang.max())[0][-1]]
    thumb_row = arm(np.array([thumb]))[0, 1]
    hand = [(0.16, 0.76), (0.40, 1.0)]

    def upright(sx, x, top, low, zc, rz, power=2.0):
        a = np.radians(45 + 45 * np.arange(ARM_N))
        return skin.ring(np.stack([np.full(ARM_N, sx * x),
                                   (top + low) / 2 - (low - top) / 2 * bend(np.sin(a), power),
                                   zc + rz * bend(np.cos(a), power)], 1))

    def shoulder_slice(sx, hole, share, x1, rz):
        """Between the armhole and the first upright slice: every point goes its
        own way out, so the slice leans as the armhole does."""
        h = np.array([skin.p[k] for k in hole]) * (sx, 1, 1)
        a = np.radians(45 + 45 * np.arange(ARM_N))
        # Under the arm the slices lie closer to the arm and a little narrower:
        # there they would bulge out of the armpit when the arm is raised
        under = np.clip(-np.sin(a), 0, 1)
        share = share ** (1 - UNDER * under)
        x = h[:, 0] + (x1 - h[:, 0]) * share
        # The drawn outline, once it is the arm's own
        top, low = arm(np.maximum(x, shoulder[0])).T
        y = (top + low) / 2 - (low - top) / 2 * np.sin(a)
        t = share * (2 - share)
        z = h[:, 2] + (z_arm + rz * np.cos(a) - h[:, 2]) * share
        z += (0.10 - 0.35 * under) * rz * np.sin(np.pi * share) * np.cos(a)
        return skin.ring(np.stack([sx * x, h[:, 1] + (y - h[:, 1]) * t, z], 1))

    def fingers(sx, palm):
        """The row of knuckles on the palm's last slice, and four fingers."""
        full = 2 * ROW * half_hand
        edge = z_arm + full * (0.5 - np.concatenate([[0], np.cumsum(BREADTH)]))
        at = lambda t: wrist + np.asarray(t) * length
        back = lambda x: arm(np.array([min(x, at(0.9))]))[0, 0]
        web = [skin.ring([(sx * at(g), back(at(g)) + down * full / 4, z) for down in (0.20, 0.44)])
               for g, z in zip(GAPS, edge)]
        roots, tops, unders = [], [], []
        for i, b in enumerate(BREADTH):
            x, z, w = at((GAPS[i] + GAPS[i + 1]) / 2 + 0.015), (edge[i] + edge[i + 1]) / 2, b * full
            m, n = skin.ring([(sx * x, back(x), z), (sx * (x - 0.02 * length), back(x) + 0.80 * w, z)])
            roots.append([web[i][0], m, web[i + 1][0], web[i + 1][1], n, web[i][1]])
            tops += [web[i][0], m]
            unders += [web[i][1], n]
        over, under = [*tops, web[4][0]], [*unders, web[4][1]][::-1]
        stitch(skin, palm, [over[:3], over[3:6], over[6:], [], under[:3], under[3:6], under[6:], []], sx, "hand")
        for i, root in enumerate(roots):
            w, z = BREADTH[i] * full, (edge[i] + edge[i + 1]) / 2
            z += (1.5 - i) * 0.10 * full / 4           # a little apart
            x0, x1 = at((GAPS[i] + GAPS[i + 1]) / 2), at(REACH[i])
            x = x0 + 0.89 * (x1 - x0)
            w *= 0.72
            new = skin.ring([(sx * x, back(x) + v * w, z + u * w) for u, v in FINGER])
            loft_arm(skin, root, new, sx, "hand")
            cap_arm(skin, new, (sx * x1, back(x1) + 0.45 * w, z), sx, "hand")

    loose, level, slices = set(), set(), []
    for sx in (1, -1):
        c = (p, q, r) if sx > 0 else (N - p, N - q, N - r)
        ring = [A[c[0]], A[c[1]], A[c[2]], B[c[2]], C[c[2]], C[c[1]], C[c[0]], B[c[0]]]
        for x in stops:
            top, low = arm(np.array([x]))[0]
            rz = (low - top) / 2 * (1 + 0.06 * (x < elbow))
            if x == stops[0]:
                hole, begin = ring, len(skin.faces)
                slices += [ring] if sx > 0 else []
                loose |= {*ring, *(R[(sx * k) % N] for R in (A, B, C) for k in (p - 1, r + 1))}
                level |= {ring[1], ring[5]}
                for share in SHOULDER:
                    new = shoulder_slice(sx, hole, share, x, rz)
                    loft_arm(skin, ring, new, sx, "arm")
                    ring = new
                    loose |= set(new)
                    level |= {new[1], new[5]}
                    slices += [new] if sx > 0 else []
            new = upright(sx, x, top, low, z_arm, rz)
            loft_arm(skin, ring, new, sx, "arm")
            if x in stops[:2] and sx > 0:
                slices.append(new)
            if x == stops[0]:
                skin.shoulders |= set(range(begin, len(skin.faces)))
            ring = new
        for i, (t, w) in enumerate(hand):
            x = np.array([wrist + t * length])
            new = upright(sx, x[0], arm(x)[0, 0], lower_edge(x)[0], z_arm, w * half_hand, 2.4)
            skip = (6, 7) if i == 1 else ()
            loft_arm(skin, ring, new, sx, "hand", skip)
            if i == 1:          # the thumb leaves the palm's front edge
                x, y, _ = skin.p[new[7]]
                skin.p[new[7]] = x, y, skin.p[new[0]][2]      # a flat web beside it
                h = hole = [ring[6], ring[7], ring[0], new[0], new[7], new[6]]
                base = np.mean([skin.p[k] for k in h], 0)
                goal = np.array([sx * thumb, thumb_row - 0.02 * length, z_arm + 1.75 * half_hand])
                # Square to the thumb: away from the fingers, and down
                d = (goal - base) * (1, 0, 1)
                d /= np.linalg.norm(d)
                away = np.array([-sx * abs(d[2]), 0, abs(d[0])])
                for t2, thick in ((root, 0.075), (0.86, 0.055)):
                    mid = base + (goal - base) * t2
                    # In the order of the hole: inner low/mid/up, outer up/mid/low
                    off = [(.6, .8), (1, 0), (.6, -.8), (-.6, -.8), (-1, 0), (-.6, .8)]
                    if thick > 0.06:      # clear of the palm at its root
                        off = [(max(u, 0.55 * u), v) for u, v in off]
                    r2 = skin.ring([mid + thick * length * (u * away + (0, v, 0)) for u, v in off])
                    web = h is hole
                    loft_arm(skin, h, r2, sx, "hand", (3,) if web else ())
                    if web:     # split so that it folds away from the index finger
                        for f in ([h[4], h[3], r2[3]], [h[4], r2[3], r2[4]]):
                            skin.faces.append(f if sx > 0 else f[::-1])
                            skin.part.append("hand")
                    h = r2
                cap_arm(skin, h, goal, sx, "hand")
            ring = new
        fingers(sx, ring)

    # ---- legs: level slices; the first joins half the hips and the crotch point
    knee, ankle, sole = front("knee")[1], front("ankle")[1], FLOOR
    # The near leg is drawn a little behind the torso's front: ease over
    groin = depth(np.array(last))[1]
    ease = 0.45 * (knee - crotch)

    def legs(y):
        w, z = leg(y), shank(y)
        t = np.clip((y - last) / ease, 0, 1)
        f = z[..., 1] + (1 - t) ** 2 * max(groin - shank(np.array(crotch + 3))[1], 0)
        return np.concatenate([w, z[..., :1], f[..., None]], -1)
    first = crotch + 0.35 * (crotch - last)
    step = 0.9 * (leg(np.array(knee))[1] - leg(np.array(knee))[0]) / 2
    foot = sole - ankle
    # Slices of the foot end a little above the ground, then a smaller sole
    down = [ankle, *place(legs, [ankle + 0.02, sole - 0.12 * foot], 3)[1:]]
    hem = form.hem() if EXTRA.get("garment") else None
    edge = [hem[1]] if hem and first + 4 < hem[1] < knee - step - 4 else []
    levels = place(legs, [first, *edge, knee - step, knee, knee + step, ankle], RINGS["leg"] - 2 - len(edge)) + down[1:]
    L = rings[-1]
    low = legs(np.array(crotch + 3))[2:].mean()
    # Under the body from the back to the front: the crotch and a point on each side
    ahead, behind = skin.p[L[0]][2], skin.p[L[N // 2]][2]
    under = skin.ring([(0, last + UNDERSIDE[1] * (crotch - last), low + UNDERSIDE[0] * (behind - low)), (0, crotch, low),
                       (0, last + UNDERSIDE[1] * (crotch - last), low + UNDERSIDE[0] * (ahead - low))])
    groins, drawn = {L[0], L[N // 2], under[1]}, {L[0], L[N // 2], under[1]}
    for sx in (1, -1):
        ring = [L[(sx * k) % N] for k in range(11)]
        for y in [*levels, sole]:
            x0, x1, b, f = legs(np.array(min(y, levels[-1])))
            if y == sole:
                d = 0.05 * foot
                x0, x1, b, f = x0 + d, x1 - d, b + d, f - d
            t = np.clip((y - ankle) / foot, 0, 1)
            q = slice_(y, x0, x1, b, f, LEG_N, 300, 2 + 0.5 * t)
            if y in edge:               # each corner on the drawn hem, and on the leg's outline there
                q[:, 1] = hem[0](q[:, 0] + FRONT_X, q[:, 2])
                q = np.array([slice_(v, *legs(np.array(v)), LEG_N, 300)[i] for i, v in enumerate(q[:, 1])])
            new = skin.ring(q * (sx, 1, 1))
            if y in edge:
                skin.hem.update(dict.fromkeys(new, y))
            if y == levels[0]:
                rear, lowest, fore = under
                loft_leg(skin, ring, new[:11], sx, "leg", skip=(10,))
                for face in ([ring[10], new[10], rear], [rear, new[10], new[11], lowest],
                             [lowest, new[11], new[0], fore], [fore, new[0], ring[0]]):
                    skin.faces.append(face if sx > 0 else face[::-1])
                    skin.part.append("leg")
                groins |= {ring[k] for k in (2, 8)} | {new[k] for k in (0, 1, 9, 10, 11)}
                drawn.add(new[11])
            else:
                loft_leg(skin, ring, new, sx, "leg" if y <= ankle + 0.01 else "foot")
            ring = new
        skin.faces.append(ring[::-1] if sx > 0 else ring)
        skin.part.append("foot")
    for points, outline in ((loose, level), (groins, drawn)):
        fair(skin, points, outline)
        split_flat(skin, [i for i, f in enumerate(skin.faces) if points & set(f)])
    if any(k in EXTRA for k in ("rows", "relief", "lines", "garment")):
        skin.neck = rings[0]
        skin.worn = form.shape(skin, m, EXTRA, rings, slices)
        split_flat(skin, [i for i, part in enumerate(skin.part) if part in ("torso", "arm")])
    return skin, rings[0], {"torso": torso, "levels": levels, "legs": legs, "joint": joint}


def fair(skin, loose, level):
    """Let the chest and the back run into the shoulders without a crease: the
    loose points move to where the skin bends the least and the most evenly.
    level: points on the drawn outline, which keep their row and offset."""
    p, n = np.array(skin.p), len(skin.p)
    link = np.zeros((n, n))
    for f in skin.faces:
        for a, b in zip(f, f[1:] + f[:1]):
            link[a, b] = link[b, a] = 1 / max(np.linalg.norm(p[a] - p[b]), 1e-6)
    used = np.nonzero(link.sum(1))[0]
    bend = np.zeros((n, n))
    bend[used] = -link[used] / link[used].sum(1)[:, None]
    bend[used, used] = 1
    near = np.nonzero((link[sorted(loose)] > 0).any(0))[0]
    bend = bend[np.unique([*near, *loose])]
    for axis in range(3):
        free = sorted(loose if axis == 2 else loose - level)
        if axis == 0:           # the middle line stays the middle line
            free = [k for k in free if p[k, 0]]
        held = np.setdiff1d(np.arange(n), free)
        p[free, axis] = np.linalg.lstsq(bend[:, free], -bend[:, held] @ p[held, axis], rcond=None)[0]
    skin.p = [tuple(q) for q in p.tolist()]


def split_flat(skin, faces):
    """Start each four-sided face at the corner whose cut leaves its two halves
    the flattest, and flattest against what they join."""
    p = np.array(skin.p)
    normal = lambda *t: (lambda n: n / max(np.linalg.norm(n), 1e-12))(np.cross(p[t[1]] - p[t[0]], p[t[2]] - p[t[0]]))
    beside = {}
    for i, f in enumerate(skin.faces):
        for a, b in zip(f, f[1:] + f[:1]):
            beside[a, b] = i
    whole = [sum(normal(f[0], f[k], f[k + 1]) for k in range(1, len(f) - 1)) for f in skin.faces]
    whole = [n / max(np.linalg.norm(n), 1e-12) for n in whole]
    for i in faces:
        f = skin.faces[i]
        if len(f) != 4:
            continue
        score = []
        for g in (f, f[1:] + f[:1]):
            u, v = normal(g[0], g[1], g[2]), normal(g[0], g[2], g[3])
            sides = [(u, g[0], g[1]), (u, g[1], g[2]), (v, g[2], g[3]), (v, g[3], g[0])]
            score.append(min([u @ v, *(n @ whole[beside[b, a]] for n, a, b in sides if (b, a) in beside)]))
        if score[1] > score[0] + 1e-6:
            skin.faces[i] = f[1:] + f[:1]


def loft_arm(skin, a, b, sx, part, skip=()):
    n = len(a)
    for i in range(n):
        j = (i + 1) % n
        if i not in skip:
            f = [a[i], b[i], b[j], a[j]]
            skin.faces.append(f if sx > 0 else f[::-1])
            skin.part.append(part)


def stitch(skin, a, runs, sx, part):
    """Join ring a to a ring with more points: runs[i] = the points of the other
    ring that a[i] reaches, in order (it may be none)."""
    n = len(a)
    last = next(r for r in runs[::-1] if r)[-1]
    out = []
    for i, run in enumerate(runs):
        for b in run:
            out.append([a[i], last, b])
            last = b
        out.append([a[i], last, a[(i + 1) % n]])
    for f in out:
        skin.faces.append(f if sx > 0 else f[::-1])
        skin.part.append(part)


def cap_arm(skin, ring, tip, sx, part):
    t = skin.ring([tip])[0]
    for i, a in enumerate(ring):
        f = [a, t, ring[(i + 1) % len(ring)]]
        skin.faces.append(f if sx > 0 else f[::-1])
        skin.part.append(part)


def loft_leg(skin, a, b, sx, part, skip=()):
    for i in range(len(a)):
        if i in skip:
            continue
        j = (i + 1) % len(a)
        f = [a[i], b[i], b[j], a[j]]
        skin.faces.append(f if sx > 0 else f[::-1])
        skin.part.append(part)


def metres(p):
    p = np.asarray(p, float)
    return np.stack([p[:, 0] * S, (FLOOR - p[:, 1]) * S, (p[:, 2] - SIDE_Z) * S], 1)


def triangles(faces):
    return np.array([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)])


# ------------------------------------------------------------------ measuring

def outline_of(p, tris, axis, along, values):
    """Smallest and largest `axis` of the mesh cut at each value of `along`."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    a, b = p[e[:, 0]], p[e[:, 1]]
    out = []
    for v in values:
        u, w = a[:, along] - v, b[:, along] - v
        k = (u * w <= 0) & (u != w)
        x = a[k, axis] + (b[k, axis] - a[k, axis]) * u[k] / (u[k] - w[k])
        out.append((x.min(), x.max()) if len(x) else (np.nan, np.nan))
    return np.array(out)


def distance(points, line):
    """From each point to a polyline."""
    line = line[~np.isnan(line).any(1)]
    a, d = line[:-1], np.diff(line, axis=0)
    t = ((points[:, None] - a) * d).sum(2) / np.maximum((d * d).sum(1), 1e-12)
    near = a + np.clip(t, 0, 1)[..., None] * d
    return np.linalg.norm(points[:, None] - near, axis=2).min(1)


def errors(skin, m, shape):
    """Distance in pixels from every measured outline point to the mesh's outline."""
    p = np.array(skin.p)
    part = np.repeat(np.array(skin.part), [len(f) - 2 for f in skin.faces])
    tris = triangles(skin.faces)
    out = {}

    def compare(name, want, axis, along, use, pick):
        v = np.arange(want[:, 0].min(), want[:, 0].max(), 0.5)
        got = outline_of(p, tris[use], axis, along, v)
        d = distance(want[:, ::-1], np.stack([got[:, pick], v], 1))
        i = int(d.argmax())
        out[name] = (d.mean(), np.percentile(d, 95), d[i], want[i])
    right = p[tris].mean(1)[:, 0] > 0
    body, limb = part == "torso", np.isin(part, ("leg", "foot")) & right
    reach = np.isin(part, ("arm", "hand")) & right
    t, d, g, k, a = (m[n] for n in ("torso", "depth", "leg", "shank", "arm"))
    c = front("armpit")[1]
    inner = front("shoulder")[0] * 0.78
    last = max(np.array(skin.p)[np.unique(tris[body])][:, 1])
    ok = ((t[:, 0] > c) | (t[:, 1] < inner)) & (t[:, 0] < last) & (t[:, 0] > front("neck")[1])
    compare("front torso", t[ok], 0, 1, body, 1)
    # The rounded edge of the sole is left out
    first, ground = shape["levels"][0], shape["levels"][-1]
    ok = (g[:, 0] > first) & (g[:, 0] < ground)
    compare("front leg, inside", g[ok][:, [0, 1]], 0, 1, limb, 0)
    compare("front leg, outside", g[ok][:, [0, 2]], 0, 1, limb, 1)
    ok = (a[:, 0] > 1.3 * front("shoulder")[0]) & (a[:, 0] < front("wrist")[0])
    compare("arm, top", a[ok][:, [0, 1]], 1, 0, reach, 0)
    compare("arm, bottom", a[ok][:, [0, 2]], 1, 0, reach, 1)
    ok = (a[:, 0] > front("wrist")[0]) & (a[:, 0] < front("fingertip")[0])
    compare("hand", np.concatenate([a[ok][:, [0, 1]]]), 1, 0, reach, 0)
    ok = (d[:, 0] > front("neck")[1]) & (d[:, 0] < last)
    compare("side torso, back", d[ok][:, [0, 1]], 2, 1, body, 0)
    compare("side torso, front", d[ok][:, [0, 2]], 2, 1, body, 1)
    ok = (k[:, 0] > first) & (k[:, 0] < ground)
    compare("side leg, back", k[ok][:, [0, 1]], 2, 1, limb, 0)
    wanted = k[ok].copy()
    wanted[:, 2] = shape["legs"](wanted[:, 0])[:, 3]
    compare("side leg, front", wanted[:, [0, 2]], 2, 1, limb, 1)
    return out


def colours(skin):
    """Skin or suit for whole bands of faces, read from the front picture."""
    a = np.load(OUT / "front.npy").astype(float)
    p, part = np.array(skin.p), np.array(skin.part)

    def look(x, row):
        u, v = subject.from_frame("front", (FRONT_X + x, row)).astype(int)
        c = np.median(a[v - 1:v + 2, u - 1:u + 2].reshape(-1, 3), 0)
        return c / c.sum()          # the hue alone, so that shadows do not count
    skin_c = look(0, 140)
    suit_c = look(0, (front("chest")[1] + front("waist")[1]) / 2)
    bands = {}
    for i, f in enumerate(skin.faces):
        limb = part[i] in ("arm", "hand")
        c = p[f].mean(0)
        # Arms go outwards, everything else down; the thumb goes with the hand
        key = ("hand",) if part[i] == "hand" else ("shoulder",) if i in skin.shoulders else (
            part[i], c[0] > 0 if part[i] != "torso" else 0, round(float(np.mean([p[k][0 if limb else 1] for k in f])), 1))
        bands.setdefault(key, []).append(i)
    out = [""] * len(skin.faces)
    for key, faces in bands.items():
        q = p[np.unique([k for i in faces for k in skin.faces[i]])]
        lo, hi = q.min(0), q.max(0)
        if key[0] == "hand":
            lo[0] = front("wrist")[0] + 2
        if key[0] == "shoulder":
            lo[0] = front("shoulder")[0]
        across = (0.35, 0.5, 0.65)
        votes = [np.abs(c - suit_c).sum() < np.abs(c - skin_c).sum() for u in across for v in (0.3, 0.5, 0.7)
                 for c in [look(lo[0] + (hi[0] - lo[0]) * u, lo[1] + (hi[1] - lo[1]) * v)]]
        for i in faces:
            out[i] = "suit" if np.mean(votes) > 0.5 else "skin"
    for i, region in (skin.worn or {}).items():
        out[i] = region
    for i in skin.shoulders if skin.worn else ():
        out[i] = "skin"
    if skin.hem:
        level = next(iter(skin.hem.values()))
        for i, f in enumerate(skin.faces):
            if part[i] == "leg":
                out[i] = "suit" if sum(0 if k in skin.hem else p[k][1] - level for k in f) < 0 else "skin"
    return out


def main():
    m = body_outline.measure()
    for root in (0.58, 0.66, 0.74):         # until the thumb stands clear of the palm
        skin, ring, shape = build(m, root)
        p = np.round(metres(skin.p), 6)
        tris = triangles(skin.faces)
        hits = crossings(p, tris)
        if not hits:
            break
    top = checks.topology(tris)
    volume = (p[tris[:, 0]] * np.cross(p[tris[:, 1]], p[tris[:, 2]])).sum() / 6
    twin = p * (-1, 1, 1)
    gap = max(np.abs(p - q).sum(1).min() for q in twin)
    n = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    thin = int((np.linalg.norm(n, axis=1) / 2 < 1e-8).sum())
    ok = (top["open_edges"] == N and top["parts"] == 1 and not hits and volume > 0 and gap < 2e-6
          and not thin and not any(top[k] for k in ("crowded_edges", "inconsistent_edges")))
    print(f"body {'PASS' if ok else 'FAIL'}  {len(tris)} tris  ({N} open edges at the neck expected)")
    print("  ", top)
    print(f"   triangles through each other {len(hits)}  degenerate {thin}  left/right difference "
          f"{gap * 1000:.6f} mm  volume {volume * 1000:.1f} litres")
    for x, y, z in hits[:8]:
        print(f"      at ({x / S:.0f}, {FLOOR - y / S:.0f}, {z / S + SIDE_Z:.0f})")
    print(f"   outline error, mesh against picture (1 px = {S * 1000:.2f} mm)")
    for name, (mean, p95, worst, where) in errors(skin, m, shape).items():
        print(f"     {name:20} avg {mean:.2f}  95% {p95:.2f}  max {worst:.2f} px at ({where[0]:.0f}, {where[1]:.0f})")
    regions = colours(skin)
    (OUT / "body.json").write_text(json.dumps(
        {"positions": p.ravel().tolist(), "faces": skin.faces, "regions": regions,
         "parts": skin.part, "neck": ring, "shoulder_line": shape["joint"]}), "utf8")
    with open(OUT / "body.obj", "w") as f:
        f.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in p)
        f.writelines("f " + " ".join(str(i + 1) for i in q) + "\n" for q in skin.faces)
    # For render_body.py: the mesh's outline in both views
    q, edges = np.array(skin.p), {}
    v = np.arange(q[:, 1].min(), q[:, 1].max(), 0.5)
    part = np.repeat(np.array(skin.part), [len(f) - 2 for f in skin.faces])
    for name, use in (("torso", part == "torso"), ("leg", np.isin(part, ("leg", "foot")) & (q[tris].mean(1)[:, 0] > 0))):
        for view, axis in (("front", 0), ("side", 2)):
            o = outline_of(q, tris[use], axis, 1, v)
            edges[f"{view}_{name}"] = np.concatenate([np.stack([o[:, i], v], 1) for i in (0, 1)])
    x = np.arange(front("armpit")[0], q[:, 0].max(), 0.5)
    o = outline_of(q, tris[np.isin(part, ("arm", "hand")) & (q[tris].mean(1)[:, 0] > 0)], 1, 0, x)
    edges["front_arm"] = np.concatenate([np.stack([x, o[:, i]], 1) for i in (0, 1)])
    np.savez(OUT / "body_overlay.npz", **{k: e[~np.isnan(e).any(1)] for k, e in edges.items()})
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
