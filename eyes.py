"""An eye as a few smooth shapes, fitted to the picture (for face_trace.py).

The drawing has the opening between the lids, the lashes round it, iris, pupil and light. Its
numbers are turned until, as blurred as the picture, it is as like the picture as it gets; the
colours are the ones that fit best. What hair hides keeps the form it starts with.

Lengths are in units (eyes to chin): across from the iris outwards, and down from it.
"""
import numpy as np

# number: (start with lashes, start without, how far it usually moves from there)
NUMBERS = {
    # The opening: its corners, how far the upper and the lower lid stand off the line between
    # them, and how steep they leave its inner and its outer end
    "in_x": (-.19, -.13, .04), "in_y": (.02, .0, .04), "out_x": (.26, .27, .05), "out_y": (.0, -.03, .05),
    "up": (.19, .14, .04), "up_in": (.6, .6, .25), "up_out": (.5, .6, .25),
    "low": (.19, .14, .04), "low_in": (.6, .6, .25), "low_out": (.6, .7, .25),
    # The lashes: their ends, their upper edge like a lid, and how far they come down at either end
    "lash_in_x": (-.21, -.16, .04), "lash_in_y": (.03, .0, .05), "tip_x": (.34, .30, .05), "tip_y": (-.15, -.06, .05),
    "lash": (.17, .15, .04), "lash_in": (.6, .6, .25), "lash_out": (.8, .7, .3),
    "down_in": (.02, .01, .06), "down_out": (.28, .03, .1), "down_end": (1.3, 1.0, .4),
    # Iris: middle, radii, how square; its colour changes from one row to another
    "iris_x": (0, 0, .03), "iris_y": (0, 0, .03), "iris_w": (.155, .10, .03), "iris_h": (.19, .16, .04), "square": (2.1, 2.6, .5),
    "from": (-.08, -.08, .06), "to": (.12, .12, .06),
    "pupil_y": (-.02, -.02, .03), "pupil_w": (.075, .05, .02), "pupil_h": (.09, .07, .02),
    "blur": (.016, .016, .006),
}
NAMES = list(NUMBERS)
SPREAD = np.array([v[2] for v in NUMBERS.values()])
HOLD = 4            # how firmly the numbers stay near their start
RIM = .87           # the iris inside its rim
WIDEST = .62        # a pupil is no wider than this share of its iris; one that seems to be is the lashes' shade
PUPIL, IRIS = NAMES.index("pupil_w"), NAMES.index("iris_w")
LAYERS = "skin", "over", "across", "lash", "white", "rim", "top", "bottom", "pupil"
FIRM = np.array([10, 10, 3, 200, 400, 60, 5, 5, 5.0])     # how many pixels it takes to move a colour from the expected one
STARTS = (0, False), (1, False), (1, True)                # with lashes or without; the last one: an iris as dark as the lashes
LEAST = {"square": 1.8, "iris_w": .05, "iris_h": .06, "pupil_w": .02, "pupil_h": .02, "blur": .006,
         **{k: .25 for k in ("up_in", "up_out", "low_in", "low_out", "lash_in", "lash_out", "down_end")}}


def bump(s, a, b):
    """0 at both ends, 1 at its highest; the smaller a and b, the steeper the ends."""
    a, b = max(a, .15), max(b, .15)
    s = np.clip(s, 1e-4, 1 - 1e-4)
    top = a / (a + b)
    return (s / top) ** a * ((1 - s) / (1 - top)) ** b


def curves(p, s):
    """The lids and the edges of the lashes at shares s of their width."""
    line = lambda a, b: p[a] + (p[b] - p[a]) * s
    lid, edge = line("in_y", "out_y"), line("lash_in_y", "tip_y")
    return (lid - p["up"] * bump(s, p["up_in"], p["up_out"]), lid + p["low"] * bump(s, p["low_in"], p["low_out"]),
            edge - p["lash"] * bump(s, p["lash_in"], p["lash_out"]),
            edge + p["down_in"] * bump(s, .5, 5) + p["down_out"] * bump(s, 5, p["down_end"]))


def between(x, y, x0, x1, high, low, blur):
    """How much of a pixel lies between two edges that run from x0 to x1."""
    s = (x - x0) / max(x1 - x0, 1e-3)
    grid = np.linspace(0, 1, 81)
    out = 1.0
    for v, sign in ((high, 1), (low, -1)):
        steep = np.gradient(v, grid) / max(x1 - x0, 1e-3)
        d = sign * (y - np.interp(s, grid, v)) / np.sqrt(1 + np.interp(s, grid, np.clip(steep, -4, 4)) ** 2)
        out = out * step(d, blur)
    return out * step(x - x0, blur) * step(x1 - x, blur)


def step(d, blur):
    return 1 / (1 + np.exp(np.clip(-1.7 * d / blur, -40, 40)))


def oval(x, y, w, h, square, blur):
    x, y = np.abs(x) / w + 1e-6, np.abs(y) / h + 1e-6
    r = (x ** square + y ** square) ** (1 / square)
    steep = r ** (1 - square) * np.hypot(x ** (square - 1) / w, y ** (square - 1) / h)
    return step((1 - r) / np.maximum(steep, 1e-6), blur)


def layers(p, x, y):
    """How much of every pixel each colour covers."""
    b, grid = max(p["blur"], .004), np.linspace(0, 1, 81)
    up, low, lash, down = curves(p, grid)
    hole = between(x, y, p["in_x"], p["out_x"], up, low, b)
    dark = between(x, y, p["lash_in_x"], p["tip_x"], lash, down, b)
    at = x - p["iris_x"], y - p["iris_y"]
    iris = hole * oval(*at, p["iris_w"], p["iris_h"], p["square"], b)
    body = hole * oval(*at, RIM * p["iris_w"], RIM * p["iris_h"], p["square"], b)
    pupil = hole * oval(at[0], at[1] - p["pupil_y"], p["pupil_w"], p["pupil_h"], 2, b)
    body, iris = np.minimum(body, iris), iris
    pupil = np.minimum(pupil, body)
    fade = np.clip((at[1] - p["from"]) / max(p["to"] - p["from"], .02), 0, 1)
    skin = (1 - hole) * (1 - dark)
    s = (x - p["lash_in_x"]) / max(p["tip_x"] - p["lash_in_x"], 1e-3)
    over = step(p["lash_in_y"] + (p["tip_y"] - p["lash_in_y"]) * np.clip(s, 0, 1) - y, 2 * b)
    return np.stack([skin * (1 - over), skin * over, skin * x, (1 - hole) * dark, hole - iris, iris - body,
                     (body - pupil) * (1 - fade), (body - pupil) * fade, pupil], -1)


def expected(x, y, c, dark):
    """Colours to begin with, and how firm they are: skin below the eye and over it, the darkest and
    the whitest there is."""
    def pick(on, order, share):
        on = on if on.sum() > 5 else order > -np.inf
        return np.median(c[on][np.argsort(order[on])][:max(int(share * on.sum()), 3)], 0)
    box, light = (np.abs(y) < .22) & (x > -.22) & (x < .3), c.sum(1)
    iris = box & (np.abs(x) < .1)
    skin = pick((y > .24) & (np.abs(x) < .2), -light, 1)
    over = pick(y < -.24, -light, 1) if (y < -.24).sum() > 5 else skin
    lash, white = pick(box, light, .08), pick(box, -c.min(1), .05)
    white = np.maximum((white + white.max()) / 2, 215)
    if dark:
        return np.stack([skin, over, 0 * skin, lash, white, *[pick(iris, light, .5)] * 4]), np.maximum(FIRM, [0, 0, 0, 0, 0, 400, 400, 400, 400])
    top, bottom = pick(iris & (y < 0), light, .8), pick(iris & (y > .05), -light, .8)
    return np.stack([skin, over, 0 * skin, lash, white, .3 * (top + bottom), top, bottom, top]), FIRM


def colours(w, c, weight, first):
    """The colours that make the layers most like the picture."""
    (first, firm), a = first, w * weight[:, None]
    return np.linalg.solve(a.T @ w + np.diag(firm), a.T @ c + firm[:, None] * first)


def placed(x, y, c, first, start):
    """Where the start's eye lies on the picture best: (across, down, how large)."""
    p, best = dict(zip(NAMES, [q[start] for q in NUMBERS.values()])), None
    x, y, c = x[::3], y[::3], c[::3]
    weight = np.ones(len(x))
    for size in (.8, .9, 1, 1.12, 1.25):
        for across in np.arange(-.12, .121, .03):
            for down in np.arange(-.06, .061, .03):
                w = layers(p, (x - across) / size, (y - down) / size)
                miss = ((w @ colours(w, c, weight, first) - c) ** 2).sum()
                miss *= 1 + .5 * (across / .12) ** 2 + .3 * (np.log(size) / .2) ** 2
                if best is None or miss < best[0]:
                    best = miss, across, down, size
    return best[1:]


def fit(x, y, c):
    """An eye for the pixels that show it, at x, y with colours c: its numbers and colours,
    where it lies (across, down, how large), and by how much it misses."""
    tries = []
    for start, dark in STARTS:
        across, down, size = at = placed(x, y, c, expected(x, y, c, dark), start)
        p, _, miss = turned((x - across) / size, (y - down) / size, c, start, dark, None, 7)
        tries.append((miss * (.93 if dark else 1), start, dark, at, p))
    _, start, dark, at, p = min(tries, key=lambda q: q[0])
    across, down, size = at
    p, k, miss = turned((x - across) / size, (y - down) / size, c, start, dark, p, 30)
    if dark:
        k["top"] = k["bottom"] = k["pupil"]
    return p, k, at, miss


def turned(x, y, c, start, dark, v, turns):
    """The numbers turned step by step, from `v` or the start: they, the colours, the miss."""
    v0 = np.array([q[start] for q in NUMBERS.values()], float)
    least = np.array([LEAST.get(k, -9) for k in NAMES])
    v = v0.copy() if v is None else np.array([v[k] for k in NAMES])
    weight, slack, first = np.ones(len(x)), 1.0, expected(x, y, c, dark)
    named = lambda v: dict(zip(NAMES, v))

    def off(v):
        w = layers(named(v), x, y)
        return np.concatenate([((w @ colours(w, c, weight, first) - c) * np.sqrt(weight)[:, None]).ravel() / 12, HOLD * (v - v0) / SPREAD])
    now = off(v)
    for turn in range(turns):
        if turn and turn % 6 == 0:           # what the drawing has no shape for counts less
            w = layers(named(v), x, y)
            miss = np.sqrt(((w @ colours(w, c, weight, first) - c) ** 2).mean(1))
            weight = 1 / (1 + (miss / 30) ** 2)
            now = off(v)
        steps = .05 * SPREAD
        J = np.stack([(off(v + h * e) - now) / h * s for e, h, s in zip(np.eye(len(v)), steps, SPREAD)], 1)
        H, g = J.T @ J, J.T @ now
        gain = 0
        for _ in range(6):
            new = np.maximum(v - np.linalg.solve(H + slack * np.diag(np.diag(H)), g) * SPREAD, least)
            new[PUPIL] = min(new[PUPIL], WIDEST * new[IRIS])
            then = off(new)
            if then @ then < now @ now:
                gain = now @ now - then @ then
                v, now, slack = new, then, max(slack / 4, 1e-3)
                break
            slack *= 4
        if gain < 2e-3 * (now @ now) and turn > 7:
            break
    w = layers(named(v), x, y)
    k = colours(w, c, weight, first)
    return named(v), dict(zip(LAYERS, k)), float(np.sqrt(((w @ k - c) ** 2).mean()))


def light(p, k, x, y, c):
    """The light in an iris: (across from its middle, down, radius, colour), or None."""
    dx, dy = x - p["iris_x"], y - p["iris_y"]
    inside = (np.hypot(dx / p["iris_w"], dy / p["iris_h"]) < .8)
    more = np.where(inside, c.sum(1) - (layers(p, x, y) @ np.stack([k[n] for n in LAYERS])).sum(1), 0)
    top = more.argmax()
    near = (np.hypot(x - x[top], y - y[top]) < .1) & (more > .3 * more[top])
    if more[top] < 200 or c[top].min() < 110 or c[top].sum() < .75 * k["skin"].sum():
        return None
    share, pixel = more[near] / more[top], np.median(np.diff(np.unique(np.round(y, 6))))
    return ((dx[near] * share).sum() / share.sum(), (dy[near] * share).sum() / share.sum(),
            float(np.clip(pixel * np.sqrt(share.sum() / np.pi), .02, .06)), (c[top] + 255) / 2)


SHARES = np.array([0, .015, .06, .15, .28, .43, .58, .73, .86, .95, .99, 1])


def shapes(p, k, place, lid):
    """An eye in the words of face_paint.py. `place`: its numbers -> pixels of the picture;
    `lid`: the colour of the skin over the lashes, or None."""
    up, low, lash, down = curves(p, SHARES)
    colour = lambda c: "#" + "".join(f"{int(round(v)):02x}" for v in np.clip(c, 0, 255))
    at = lambda x, y: "%.1f %.1f" % place(x, y)
    row = lambda y: "%.1f" % place(0, y)[1]
    def ring(x0, x1, high, below, name, c):
        x = x0 + (x1 - x0) * SHARES
        both = [*zip(x, high), *list(zip(x, np.maximum(high, below)))[-2:0:-1]]
        return f"shape {colour(c)}  {' '.join(at(*q) for q in both)}     # {name}"

    def round_(c, size, w, h, down=0):
        """An oval round the iris's middle."""
        x, y = p["iris_x"], p["iris_y"] + down
        if abs(p["square"] - 2) < .2 or down:
            (a, b), (d, e) = place(x, y), place(x + size * w, y + size * h)
            return f"in ellipse {c}  {a:.1f} {b:.1f} {abs(d - a):.2f} {abs(e - b):.2f}"
        t = np.arange(16) / 16 * 2 * np.pi
        r = (np.abs(np.cos(t)) ** p["square"] + np.abs(np.sin(t)) ** p["square"]) ** (-1 / p["square"])
        return f"in shape {c}  " + " ".join(at(x + size * w * a, y + size * h * b) for a, b in zip(r * np.cos(t), r * np.sin(t)))
    out = []
    if lid is not None:
        out.append(ring(p["lash_in_x"], p["tip_x"], lash - .075 * bump(SHARES, .5, .7), lash + .02, "lid", lid))
    out.append(ring(p["lash_in_x"], p["tip_x"], lash, down, "lashes", k["lash"]))
    out.append(ring(p["in_x"], p["out_x"], up, low, "white", np.maximum((k["white"] + k["white"].max()) / 2, 225)))
    top, bottom, pupil = k["top"], k["bottom"], k["pupil"]
    w, h, y = p["iris_w"], p["iris_h"], p["iris_y"]
    if np.abs(bottom - pupil).sum() < 90:           # one dark spot
        out.append(round_(colour((top + bottom + 2 * pupil) / 4), 1, w, h))
        return out
    out.append(round_(f"{colour(.8 * top)} to {colour(.55 * bottom)} {row(y - .4 * h)} {row(y + .5 * h)}", 1, w, h))
    out.append(round_(f"{colour(top)} to {colour(bottom)} {row(y + p['from'])} {row(y + p['to'])}", RIM, w, h))
    out.append(round_(colour(pupil), 1, p["pupil_w"], p["pupil_h"], p["pupil_y"]))
    return out
