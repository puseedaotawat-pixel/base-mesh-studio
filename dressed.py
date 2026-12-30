"""The body under hair and clothes, for facet.py: stands in for the outline that facet.Outline
measures on a bare figure.

Where skin shows, the picture's own outline counts. Everywhere else the body has the size
that the style's body has in the measures of this character, and stays inside the
clothes, less their thickness.
"""
import numpy as np

import sheet
from sheet import SKIN, unlike

CLOTH = 0.004       # thickness of clothes, in shares of the figure's height
BARE = 0.7          # share of skin below the neck from which on it is only hair that hides something
CLOSE = 1.07        # clothes no wider than this times the body are taken to lie on it
BROW = 0.08         # where hair hides the forehead, it is taken to stand this much ahead of the root of the nose, in units
LINE = 0.075        # a line drawn round the face is no thicker, in units (eyes to chin)
LOOSE = 1.22        # from here on they tell nothing about its width
DRAWN = .007, .016  # of real people skin is looked for so far inside the edge of the figure, in shares of its height: nearer the edge is in the shade
THROAT = 1.35       # and their neck at most this much
LARGER = 1.8        # a bare arm of theirs is at most this much thicker than the style's


def under(body, cloth):
    """The body's size below clothes that reach out to `cloth`: never beyond them, on them where they are tight."""
    r = cloth / np.maximum(body, 1e-6)
    return body * np.where(r < CLOSE, r, np.interp(r, [CLOSE, LOOSE], [CLOSE, 1]))


def steady(v, r=6):
    """Without rows that stand out from their neighbours."""
    near = np.lib.stride_tricks.sliding_window_view(np.pad(v, r, "edge"), 2 * r + 1)
    middle = np.median(near, 1)
    return np.where(np.abs(v - middle) > 3, middle, v)


def share_of(got, plain, sure, usual):
    """How much larger than the style's an organ is: where its skin shows if enough of it does, else by all of it.
    got, plain: its size by row, and that of the style's body."""
    ok = np.isfinite(got) & (plain > 1)
    if ok.sum() < 3:
        return usual
    use = ok & sure if (ok & sure).sum() > max(.12 * ok.sum(), 3) else ok
    return float(np.median(got[use] / plain[use]))


class Under:
    """Widths by row, depths by row and the arm's edges, as facet.Outline gives them. `a`: the marks
    of the style's body, `own`: its outline, `heights`: the marks that both have in common."""
    def __init__(self, a, own, m, pictures, heights, human=False):
        self.a, self.m, self.own, self.human = a, m, own, human
        one = len({m.data["views"][v].get("image") for v in ("front", "side")}) == 1
        self.see = see = sheet.Sheet(pictures["front"], None if one else pictures["side"])
        self.front = see.f.on
        self.tall = m.row("sole") - m.crown
        self.rows = np.arange(np.ceil(m.crown) + 1, np.floor(m.row("sole")) - 1)
        to = lambda x: np.array([x.row(k) for k in heights])
        self.old_rows = np.interp(self.rows, to(m), to(a))      # the same heights on the style's body
        self.head = m.at("cheek")[0] / a.at("cheek")[0]
        span = lambda x: x.row("crotch") - x.row("shoulder")
        self.body = (m.at("shoulder")[0] / a.at("shoulder")[0] + span(m) / span(a)) / 2
        self.skin, self.skin_side = ((unlike(g.a, see.face.shades()) < SKIN) & g.on for g in (see.f, see.s))
        chin, neck, top = m.row("chin"), m.row("neck"), m.row("shoulder")
        low = self.f_row(neck)
        self.cloth = 0 if self.skin[low:].sum() > BARE * see.f.on[low:].sum() else CLOTH * self.tall      # underwear lies on the skin
        self.arms, self.slight = see.arms(), False
        if see.flat:            # the trunk under level arms was narrower than the head let expect: that is the body's measure (Sheet.points)
            _, trunk = see.underarm(self.f_row(top))
            if trunk and abs(sheet.OUTSIDE * trunk / m.at("shoulder")[0] - 1) < .02:
                self.body, self.slight = m.at("shoulder")[0] / a.at("shoulder")[0], True
        # The head's measure down to the chin, the body's from the neck on
        self.size = np.interp(self.rows, [chin, neck], [self.head, self.body])

    # The picture's rows and columns inside the figures
    def f_row(self, y):
        return int(np.clip(y - self.see.f.y0, 0, self.see.f.tall - 1))

    def s_row(self, y):
        s = self.see.s
        return int(np.clip((y - self.m.crown) / self.m.k + self.m.side_crown - s.y0, 0, s.tall - 1))

    def base(self, name, i):
        return np.interp(self.old_rows, self.own["rows"], np.array(self.own[name])[:, i])

    def sides(self, y):
        """The figure in a row of the front view, on both sides: the first stretch from the middle, as
        (inner edge, 0 where it goes on across the middle; outer edge)."""
        r, f = self.f_row(y), self.see.f
        x, out = np.arange(f.on.shape[1] + 1) + f.x0 - self.m.zero, []
        for sign, line in zip((-1, 1), self.arms):
            free = line[line[:, 1] > 0]
            arm = () if self.see.flat else free[(free[:, 0] == r) & (free[:, 2] - free[:, 1] < 1.5 * np.median(free[:, 2] - free[:, 1])), 1]
            part = None
            for a, b in sorted(sorted((x[a] * sign, x[b] * sign)) for a, b in sheet.runs(f.on[r])):
                if b < 1.5 or b - a < 2:
                    continue
                if len(arm) and a > arm[0] - 1 or part and a - part[1] > .012 * self.tall:      # smaller gaps are flaws of the mask
                    break
                part = (part[0] if part else max(a, 0.0), b)
            out.append(part)
        return out if all(out) else None

    def half_width(self):
        m, rows = self.m, self.rows
        out, inside = self.base("width", 0) * self.size, self.base("width", 1) * self.size
        jaw = self.see.jaw([self.f_row(y) for y in rows], True)
        for i in np.nonzero(~np.isnan(jaw))[0]:         # hair hides some of it: it is no narrower than what shows
            if jaw[i] > .93 * out[i]:
                out[i] = min(jaw[i], 1.2 * out[i])
        if self.human:
            at = (rows > m.row("chin")) & (rows < m.row("neck") + .02 * self.tall)
            out[at] *= self.throat(rows[at], out[at])
        feet, shown = [], np.zeros(len(rows), bool)
        crotch = m.row("crotch")
        first = m.row("armpit") if self.see.flat else max(l[l[:, 1] > 0][0, 0] for l in self.arms) + self.see.f.y0
        for i, y in enumerate(rows):
            q = self.sides(y) if y > first else None            # above, the arms are in the way
            if q is None:
                continue
            thin = min(q, key=lambda e: e[1] - e[0])            # what hangs on one side is not the body
            lo, hi = np.mean(q, 0) if abs(q[0][1] - q[1][1]) < .012 * self.tall else thin
            if y > m.row("ankle"):          # a shoe: only where the foot stands is seen
                feet.append((i, (lo + hi) / 2 - (out[i] + inside[i]) / 2))
                continue
            if y <= crotch + 2:
                shown[i] = self.bare(y, hi)
                out[i] = self.meet(out[i], hi, shown[i])
            elif min(q[0][0], q[1][0]) > 0:                      # the ground shows between the legs
                middle, half, body = (lo + hi) / 2, (hi - lo) / 2, (out[i] - inside[i]) / 2
                shown[i] = self.bare(y, hi) and self.bare(y, lo, -1)
                half = self.meet(body, half, shown[i])
                out[i], inside[i] = middle + half, middle - half
        if feet:
            aside = np.median([q for _, q in feet])
            out[feet[0][0]:] += aside
            inside[feet[0][0]:] += aside
        return self.organs(steady(out), steady(inside), shown)

    def foot(self):
        """What a foot reaches in the pictures: (inside, outside, heel, toes) from the middle, or None where they do not
        show. In a shoe it is smaller than what shows."""
        m, tall = self.m, self.tall
        low = m.row("ankle") + .3 * (m.row("sole") - m.row("ankle"))
        rows, back, ahead = self.rows[self.rows > low], self.base("depth", 0) * self.size, self.base("depth", 1) * self.size
        front = [q for y in rows if (q := self.sides(y))]
        side = [q for y in rows if (q := self.edges(y, back.min(), ahead[self.rows > low].max()))]
        if len(front) < 3 or len(side) < 3:
            return None
        front, side = np.array(front).mean(1), np.array([[a[0], b[0]] for a, b in side])
        r = self.f_row(low)
        on = self.see.f.on[r:]
        shoe = 0 if self.skin[r:][on].mean() > .5 else CLOTH * tall
        box = [front[:, 0].min() + shoe, front[:, 1].max() - shoe, side[:, 0].min() + shoe, side[:, 1].max() - shoe]
        return box if box[0] > 0 and .04 * tall < box[1] - box[0] < box[3] - box[2] < .2 * tall else None

    def throat(self, rows, plain):
        """How much wider than the style's the neck is where it comes out of the collar: up to the end of its skin,
        and the line round that, or of the figure."""
        f, seen = self.see.f, []
        for y, w in zip(rows, plain):
            r, half = self.f_row(y), []
            for sign in (-1, 1):
                x = np.clip((self.m.zero - f.x0 + sign * np.arange(int(2 * w))).astype(int), 0, f.on.shape[1] - 1)
                skin = sheet.runs(self.skin[r, x], .005 * self.tall)
                ends = np.nonzero(~f.on[r, x])[0]
                if skin:
                    half.append(min(max(skin, key=lambda q: q[1] - q[0])[1] + .004 * self.tall, ends[0] if len(ends) else 9e9))
            if len(half) == 2:
                seen.append(np.mean(half) / w)
        return float(np.clip(np.median(seen), 1, THROAT)) if len(seen) > 3 else 1.

    def nape(self, back, ahead, seen):
        """(how much deeper than the style's the neck is, how far ahead of that its middle lies): its front shows, and
        nothing that stands behind it is nearer than its back."""
        m, rows = self.m, self.rows
        at = np.nonzero((rows > m.row("chin") + .005 * self.tall) & (rows < m.row("neck") + .03 * self.tall))[0]
        lo, hi = [seen[i][0][0] for i in at if seen[i]], [seen[i][1][0] - ahead[i] for i in at if seen[i] and seen[i][1][1]]
        if len(lo) < 5 or len(hi) < 3:
            return 1., 0.
        i = at[len(at) // 2]
        front, deep = ahead[i] + np.median(hi), ahead[i] - back[i]
        more = float(np.clip((front - max(lo) - self.cloth) / deep, 1, THROAT))
        return more, float(front - more * deep / 2 - (ahead[i] + back[i]) / 2)

    def organs(self, out, inside, shown):
        """The style's body with every organ as wide as the picture's: its own shape stays, only its size is taken
        from there. Of the legs also where they stand."""
        m, rows = self.m, self.rows
        plain, plain_in = self.base("width", 0), self.base("width", 1)
        neck, armpit, waist, crotch, knee, ankle = (m.row(k) for k in ("neck", "armpit", "waist", "crotch", "knee", "ankle"))
        part = lambda a, b: (rows > a) & (rows < b)
        size = lambda got, own, a, b: share_of(got[part(a, b)], own[part(a, b)], shown[part(a, b)], self.body)
        chest, hips = (armpit + waist) / 2, (waist + crotch) / 2
        knots = [(chest, size(out, plain, armpit, (chest + waist) / 2)), (waist, size(out, plain, (chest + waist) / 2, (waist + hips) / 2)),
                 (hips, size(out, plain, (waist + hips) / 2, crotch))]
        trunk = plain * np.interp(rows, *zip(*knots))
        # A leg: how thick the thigh and the calf are, and a straight line for how far aside it stands
        half, middle = (plain - plain_in) / 2, (plain + plain_in) / 2
        got, stands = (out - inside) / 2, (out + inside) / 2
        spans = (crotch + .3 * (knee - crotch), knee + .1 * (ankle - knee)), (knee, ankle)
        thick = self.alike([size(got, half, *q) for q in spans], [shown[part(*q)] for q in spans])
        half = half * np.interp(rows, ((crotch + knee) / 2, (knee + ankle) / 2), thick)
        legs = part(crotch + .3 * (knee - crotch), ankle)
        line = np.polyfit(rows[legs], (stands - middle * self.body)[legs], 1)
        middle = middle * self.body + np.polyval(line, np.minimum(rows, ankle))
        t = np.clip((rows - crotch) / (.45 * (knee - crotch)), 0, 1)
        t = t * t * (3 - 2 * t)
        new, new_in = np.where(rows > crotch, (1 - t) * trunk + t * (middle + half), trunk), np.maximum(middle - half, 0)
        new_in = np.where(rows > crotch + 2, t * new_in + (1 - t) * inside, 0)
        below = rows > armpit
        return np.stack([np.where(below, new, out), np.where(below, new_in, inside)], 1)

    def alike(self, sizes, shown):
        """Of real people a part of a limb that clothes hide is as much thicker than the style's as the one that shows."""
        a, b = (q.mean() > .25 if len(q) else False for q in shown)
        if not self.human or a == b:
            return sizes
        return [sizes[0 if a else 1]] * 2

    def bare(self, y, x, way=1):
        """Skin shows at the edge x (from the middle) of the front view, on both sides."""
        r = self.f_row(y)
        ok = 0
        for sign in (-1, 1):
            c = self.m.zero + sign * (x - way * (np.linspace(*DRAWN, 5) * self.tall if self.human else np.array([2.0, 3.5, 5]))) - self.see.f.x0
            ok += self.skin[max(r - 1, 0):r + 2, np.clip(c.astype(int), 0, self.skin.shape[1] - 1)].mean() > .6
        return ok == 2

    def meet(self, body, edge, bare):
        return edge if bare else under(body, edge - self.cloth)

    def edges(self, y, back, ahead):
        """The figure in a row of the side view where the body is, from about `back` to `ahead` (hair or a
        cape may hang apart from it): how far back and how far ahead it reaches, each with whether skin
        shows there."""
        m, s, r = self.m, self.see.s, self.s_row(y)
        ahead_of = lambda c: (s.column(c) - m.side_zero) * m.facing * m.k
        parts = [p for p in sheet.runs(s.on[r], sheet.FLAW * s.tall) if min(map(ahead_of, p)) < ahead and max(map(ahead_of, p)) > back]
        if not parts or parts[-1][1] - parts[0][0] < 8:
            return None
        a, b = parts[0][0], parts[-1][1]
        near, far = [int(q * s.tall) for q in DRAWN] if self.human else (1, 5)
        bare = [self.skin_side[max(r - 1, 0):r + 2, q].mean() > .6 for q in (slice(a + near, a + far), slice(b - far, b - near))]
        return sorted(zip((ahead_of(a), ahead_of(b)), bare))

    def depth(self):
        m, rows = self.m, self.rows
        back, ahead = self.base("depth", 0) * self.size, self.base("depth", 1) * self.size
        # Where the head and the trunk are held: the face where the picture has it, the legs over the feet
        shift = m.ahead("nose_tip") - self.a.ahead("nose_tip") * self.head
        t = np.interp(rows, [m.row("neck"), m.row("crotch")], [1, 0])
        if self.slight:         # a large head on a slight body: the nose does not tell where the trunk is
            up = np.clip((m.row("neck") - rows) / (m.row("neck") - m.row("chin")), 0, 1)
            t, shift = up * shift + (1 - up) * self.lean(back, ahead), 1
        back, ahead = back + t * shift, ahead + t * shift
        seen = [self.edges(*q) for q in zip(rows, back, ahead)]
        # Below the hands a leg that is bare, or in close boots, tells where it stands: how it is bent
        bend = {m.row("crotch"): 0, m.row("ankle"): 0}
        for i, y in enumerate(rows):
            if max(m.row("fingertip") + .02 * self.tall, m.row("crotch")) < y < m.row("ankle") and seen[i]:
                (lo, _), (hi, _) = seen[i]
                if .75 < (hi - lo) / (ahead[i] - back[i]) < LOOSE:
                    bend[y] = (lo + hi - back[i] - ahead[i]) / 2
        bend = np.interp(rows, *zip(*sorted(bend.items())))
        back, ahead = back + bend, ahead + bend
        shown = np.zeros(len(rows), bool)
        self.collar = self.nape(back, ahead, seen) if self.human else None
        for i, y in enumerate(rows):
            if not seen[i]:
                continue
            (lo, lo_bare), (hi, hi_bare) = seen[i]
            if m.row("brow_inner") < y < m.row("chin"):
                ahead[i] = hi
            elif m.row("neck") < y < m.row("ankle"):
                middle, shown[i] = (back[i] + ahead[i]) / 2, lo_bare and hi_bare
                if self.human and shown[i]:
                    back[i], ahead[i] = lo, hi
                    continue
                if self.human and m.row("armpit") + .04 * self.tall < y < m.row("crotch") and hi - lo > ahead[i] - back[i]:
                    aside = (lo + hi) / 2 - middle          # it is in the middle of its clothes
                    middle, back[i], ahead[i] = middle + aside, back[i] + aside, ahead[i] + aside
                ahead[i] = middle + under(ahead[i] - middle, max(hi - middle - self.cloth * (not hi_bare), 1))
                back[i] = middle - under(middle - back[i], max(middle - lo - self.cloth * (not lo_bare), 1))
        return self.deep_organs(steady(back), steady(ahead), shown)

    def deep_organs(self, back, ahead, shown):
        """As organs(), for the side view."""
        m, rows = self.m, self.rows
        lo, hi = self.base("depth", 0), self.base("depth", 1)
        at = [m.row(k) for k in ("neck", "armpit", "waist", "crotch", "knee", "ankle")]
        neck, armpit, waist, crotch, knee, ankle = at
        half, got, aside = (hi - lo) / 2, (ahead - back) / 2, (ahead + back - (hi + lo) * self.size) / 2
        # (from, to, middle): neck, chest, waist, hips, thigh, calf
        spans = [(neck, .5 * (neck + armpit), neck), (.4 * neck + .6 * armpit, .5 * (armpit + waist), armpit), (.5 * (armpit + waist), .5 * (waist + crotch), waist),
                 (.5 * (waist + crotch), crotch, .3 * waist + .7 * crotch), (crotch + .1 * (knee - crotch), knee, .5 * (crotch + knee)), (knee, ankle, .5 * (knee + ankle))]
        size, moved = [], []
        for a, b, c in spans:
            q = (rows > a) & (rows < b)
            size.append((c, share_of(got[q], half[q], shown[q], self.body)))
            moved.append((c, float(np.median(aside[q])) if q.any() else 0.))
        if self.human:          # the arms and what they carry hide the chest above the armpits
            size[0], moved[0] = (neck, self.body * self.collar[0]), (neck, moved[0][1] + self.collar[1])
        legs = self.alike([s for _, s in size[4:]], [shown[(rows > a) & (rows < b)] for a, b, _ in spans[4:]])
        size[4:] = [(c, s) for (c, _), s in zip(size[4:], legs)]
        middle = (hi + lo) / 2 * self.size + np.interp(rows, *zip(*moved))
        half = half * np.interp(rows, *zip(*size))
        t = np.clip((rows - neck) / max(.5 * (armpit - neck), 1), 0, 1)          # the head keeps what was measured
        if self.human:
            t = np.clip((rows - m.row("chin")) / (.02 * self.tall), 0, 1)
        foot = np.clip((rows - ankle) / max(.3 * (m.row("sole") - ankle), 1), 0, 1)
        half = (1 - foot) * half + foot * (hi - lo) / 2 * self.size
        return np.stack([(1 - t) * back + t * (middle - half), (1 - t) * ahead + t * (middle + half)], 1)

    def profile(self):
        """The front edge of the face from the forehead to the chin, where the side view shows its skin, if only behind
        a line that is drawn round it: (rows, how far ahead), or None."""
        m, s, found = self.m, self.see.s, {}
        unit = m.row("chin") - m.row("iris")
        line = max(LINE * unit / m.k, 5)
        for y in self.rows[(self.rows > m.row("iris") - .1 * unit) & (self.rows < m.row("chin") - .04 * unit)]:
            r = self.s_row(y)
            on = np.nonzero(s.on[r])[0]
            if len(on) and self.skin_side[r, max(int(on[-1] + 1 - line), 0):on[-1] + 1].any():
                found[y] = (s.column(on[-1] + 1) - m.side_zero) * m.facing * m.k
        rows, v = np.array(list(found)), np.array(list(found.values()))
        if len(rows) < .7 * unit or np.diff(rows).max() > .15 * unit:
            return None
        # A strand of hair that hangs down beside the eye stands out from the rows below
        ok = np.array([y > m.row("iris") + .1 * unit or a < np.median(v[(rows > y) & (rows < y + .2 * unit)]) + .04 * unit for y, a in zip(rows, v)])
        rows, v = rows[ok], v[ok]
        neck = np.nonzero((np.diff(v) < -.15 * unit) & (rows[1:] > m.row("iris") + .7 * unit))[0]        # past the chin
        if len(neck):
            rows, v = rows[:neck[0] + 1], v[:neck[0] + 1]
        up, brow = self.forehead(unit, line)
        low = rows > up[-1]
        return np.concatenate([up, rows[low]]), np.concatenate([brow, v[low]])

    def forehead(self, unit, line):
        """The front edge of the forehead, from its foremost row down to the root of the nose. Hair stands ahead of it: it
        ends where the skin ends, followed upwards from between the eyes. Skin that hair covers makes it look farther
        back, never farther ahead."""
        m, s = self.m, self.see.s
        eyes, scale = m.row("iris"), unit / m.k
        ahead = lambda c: (s.column(c) - m.side_zero) * m.facing * m.k
        found, drawn, last = {}, [], None
        for y in np.arange(np.floor(eyes + .25 * unit), eyes - .65 * unit, -1):
            r = self.s_row(y)
            x = np.nonzero(self.skin_side[r])[0]
            runs = [g for g in np.split(x, np.nonzero(np.diff(x) > 1)[0] + 1) if len(g) > max(.03 * scale, 2)] if len(x) else []
            ends = np.array([ahead(g[-1] + 1) for g in runs])
            if last is None:            # below the eyes nothing hides the skin
                if len(ends):
                    last = ends[-1], y
                continue
            ends = ends[ends < last[0] + .03 * unit + .5 * (last[1] - y)]           # what starts farther ahead is hair of the skin's colour
            if not len(ends):
                continue
            found[y] = ends[-1]
            if y > eyes and s.on[r].any():
                drawn.append(ahead(np.nonzero(s.on[r])[0][-1] + 1) - ends[-1])
            if ends[-1] > last[0] - .04 * unit:
                last = ends[-1], y
        rows = np.array(sorted(found))
        v = np.array([found[y] for y in rows]) + (np.clip(np.median(drawn), 0, 1.3 * line * m.k) if drawn else 0)      # a line round the face counts as face
        v = np.array([np.median(v[np.abs(rows - y) < .04 * unit]) for y in rows])
        root = v[rows > eyes - .1 * unit].min()
        above = rows < eyes - .2 * unit
        if above.sum() > .08 * unit and v[above].max() > root + .3 * BROW * unit:
            top = np.nonzero(above & (v > v[above].max() - .015 * unit))[0][0]
        else:
            y, r = eyes - .35 * unit, self.s_row(eyes - .35 * unit)
            hair = ahead(np.nonzero(s.on[r])[0][-1] + 1) if s.on[r].any() else 9e9
            rows, v, top = np.array([y, *rows[rows > eyes - .1 * unit]]), np.array([min(root + BROW * unit, hair), *v[rows > eyes - .1 * unit]]), 0
        ok = np.arange(len(rows)) >= top
        rows, v = rows[ok], v[ok]
        for f in (np.max, np.min):          # strands before it leave notches
            v = np.where(rows < eyes - .15 * unit, [f(v[np.abs(rows - y) < .08 * unit]) for y in rows], v)
        return rows[rows < eyes + .1 * unit], v[rows < eyes + .1 * unit]

    def cheeks(self):
        """How wide the lower face is where the picture shows it: (rows, half its width, whether nothing hides its edge)."""
        m, e, on = self.m, self.see.face, self.see.f.on
        unit = m.row("chin") - m.row("iris")
        rows = np.arange(np.ceil(m.row("iris") + .3 * unit), m.row("chin") - .2 * unit)
        x, line = self.see.jaw([self.f_row(y) for y in rows], True), int(LINE * unit)
        free = np.zeros(len(rows), bool)
        for i in np.nonzero(~np.isnan(x))[0]:
            past = [np.nonzero(~on[self.f_row(rows[i]), [e.at(sx, x[i] + d) for d in range(line + 2)]])[0] for sx in (-1, 1)]
            if all(map(len, past)):         # the ground begins there, perhaps behind a line that is drawn round the face
                free[i], x[i] = True, x[i] + np.mean([p[0] for p in past])
        ok = ~np.isnan(x)
        rows, x, free = rows[ok], x[ok], free[ok]
        # Upwards from the chin the skin suddenly reaches much farther: from there on it is the ear's
        ear = np.nonzero((x[:-1] - x[1:] > .12 * unit) & (np.diff(rows) < 4))[0]
        low = ear[-1] + 1 if len(ear) and ear[-1] + 1 > .1 * unit else 0          # (a row or two do no harm)
        return rows[low:], x[low:], free[low:]

    def ear(self):
        """The edge of an ear that both sides of the front view show: (rows, how far from the middle), or None."""
        m, a, e = self.m, self.a, self.see.face
        self.see.ears(*(d * self.head / e.unit for d in (a.at("ear_top")[0], a.ahead("nose_tip") - a.ahead("ear_top"))))
        if self.see.ear_rim is None:
            return None
        rows, x = self.see.ear_rim
        k, step = int(x.argmax()), lambda i: abs(x[i] - x[i - 1]) > .1 * e.unit or rows[i] - rows[i - 1] > 2
        top = next((i for i in range(k, 0, -1) if step(i)), 0)
        low = next((i for i in range(k + 1, len(x)) if step(i)), len(x))
        if low - top < .4 * e.unit:         # hair hides some of it
            return None
        return rows[top:low] + self.see.f.y0, x[top:low]

    def lean(self, back, ahead):
        """How far ahead of the style's the neck and the trunk are, by row: where the clothes lie close, their
        middle tells it, and the throat, if it is bare."""
        m, found = self.m, {}
        for i, y in enumerate(self.rows):
            q = self.edges(y, back[i], ahead[i]) if m.row("neck") < y < m.row("waist") + .3 * (m.row("crotch") - m.row("waist")) else None
            if q is None:
                continue
            (lo, _), (hi, bare) = q
            if y < m.row("shoulder") - .5 * (m.row("shoulder") - m.row("neck")):
                if bare:
                    found[y] = hi - ahead[i]
            elif y > m.row("shoulder") and .75 < (hi - lo) / (ahead[i] - back[i]) < LOOSE:
                found[y] = (lo + hi - back[i] - ahead[i]) / 2
        if len(found) < 10:
            return np.zeros(len(self.rows))
        far = lambda y: (y - m.row("neck")) / (m.row("waist") - m.row("neck"))
        rows, v = far(np.array(list(found))), np.array(list(found.values()))
        w = np.ones(len(v))
        for _ in range(15):             # a straight line that few of the rows may miss
            c = np.polyfit(rows, v, 1, w=w)
            w = 1 / np.maximum(np.abs(v - np.polyval(c, rows)), 1) ** .5
        # Below the waist it is less and less: the figure stands where the side view has its feet
        return np.polyval(c, np.clip(far(self.rows), 0, 1)) * np.interp(self.rows, [m.row("waist"), m.row("knee")], [1, 0])

    def arm(self):
        m = self.m
        joint, elbow, wrist, tip = (m.at(k) for k in ("shoulder", "elbow", "wrist", "fingertip"))
        lengths = np.cumsum([np.linalg.norm(b - a) for a, b in ((joint, elbow), (elbow, wrist), (wrist, tip))])
        return joint, elbow, wrist, lengths

    def thickness(self, stations):
        """Above and below the arm's axis, at distances from the joint."""
        m, a, f = self.m, self.a, self.see.f
        joint, elbow, wrist, lengths = self.arm()
        old = [a.at(k) for k in ("shoulder", "elbow", "wrist", "fingertip")]
        old = np.cumsum([np.linalg.norm(q - p) for p, q in zip(old, old[1:])])
        there = np.interp(stations, [0, *lengths], [0, *old])
        out = np.stack([np.interp(there, self.own["stations"], np.array(self.own["arm"])[:, i]) for i in (0, 1)], 1) * self.body
        plain, shown = out / self.body, np.zeros(len(stations), bool)
        for i, d in enumerate(stations):
            upper = np.linalg.norm(elbow - joint)
            p, q, t = (joint, elbow, d) if d < upper else (elbow, wrist, d - upper)
            way = (q - p) / np.linalg.norm(q - p)
            up = np.array([way[1], -way[0]])                # outwards, which is up once the arm is level
            for j, turn in enumerate((up, -up)):
                got = []
                for sign in (-1, 1):
                    u = np.arange(0, 3 * out[i, j] + 4, .5)
                    c = p + way * t + turn * u[:, None]
                    y = np.clip(c[:, 1] - f.y0, 0, f.tall - 1).astype(int)
                    x = np.clip(m.zero + sign * c[:, 0] - f.x0, 0, f.on.shape[1] - 1).astype(int)
                    on, skin = f.on[y, x], self.skin[y, x]
                    end = int(np.argmin(on)) if not on.all() else len(u) - 1
                    if self.human:
                        end = int(np.argmin(on)) if not on.all() else end
                        got.append((u[end], skin[int(.3 * end):max(int(.75 * end), 1)].mean() > .7 and not on.all()))
                        continue
                    got.append((u[end], skin[max(end - 8, 0):max(end - 2, 1)].mean() > .7 and not on.all()))
                edge = np.mean([g[0] for g in got])
                if self.human:          # (a side with a band's tie hanging before it shows no skin)
                    shown[i] = all(g[1] for g in got) and (j == 0 or shown[i])
                else:
                    shown[i] |= all(g[1] for g in got)
                out[i, j] = edge if all(g[1] for g in got) and edge < (LARGER if self.human else 1.4) * out[i, j] else under(out[i, j], max(edge - self.cloth, 1))
        # The upper arm and the forearm keep the shape of the style's, each in one size
        upper, size, spans = lengths[0], [], []
        for a, b in ((.25 * upper, upper), (upper, lengths[1])):
            q = (stations > a) & (stations < b)
            size.append(((a + b) / 2, share_of(out[q].sum(1), plain[q].sum(1), shown[q], self.body)))
            spans.append(shown[q])
        size = [(c, s) for (c, _), s in zip(size, self.alike([s for _, s in size], spans))]
        return plain * np.interp(stations, *zip(*size))[:, None]

    def droop(self, at=.85):
        """How far below the line of the forearm the fingers are, `at` this share of the hand, in lengths of the hand;
        the mean of both hands, or None."""
        m, f = self.m, self.see.f
        _, elbow, wrist, lengths = self.arm()
        way, hand = (wrist - elbow) / np.linalg.norm(wrist - elbow), lengths[2] - lengths[1]
        down, found = np.array([-way[1], way[0]]), []
        for sign in (-1, 1):
            u = np.arange(-.5 * hand, hand, .5)
            c = wrist + way * hand * at + down * u[:, None]
            y, x = (c[:, 1] - f.y0).astype(int), (m.zero + sign * c[:, 0] - f.x0).astype(int)
            ok = (y >= 0) & (y < f.tall) & (x >= 0) & (x < f.on.shape[1])
            on = np.zeros(len(u), bool)
            on[ok] = f.on[y[ok], x[ok]]
            if on.any():            # the topmost stretch: the thumb may hang below it
                i = int(np.argmax(on))
                n = int(np.argmin(on[i:])) if not on[i:].all() else len(on) - i
                found.append((u[i] + u[i + n - 1]) / 2 / hand)
        return float(np.mean(found)) if found else None

    def skin_colour(self):
        """The colour of the lit parts of the face. (In the shade skin is warmer.)"""
        e = self.see.face
        rows, x = slice(int(e.iris - .1 * e.unit), int(e.chin - .03 * e.unit)), slice(e.at(-1, .6 * e.unit), e.at(1, .6 * e.unit))
        c = e.f.a[rows, x][e.off[rows, x] < .12]
        light = c.sum(1)
        lo, hi = np.percentile(light, (60, 95))
        lit = c[(light >= lo) & (light <= hi)]
        tone = np.median(lit / lit.sum(1, keepdims=True), 0)
        return np.minimum(tone / tone.sum() * .97 * hi, 255)

    def ear_colour(self):
        """The shade inside the ears, from the side with more light, or None."""
        f, e, a = self.see.f, self.see.face, self.a
        tip, *_ = self.see.ears(*(d * self.head / e.unit for d in (a.at("ear_top")[0], a.ahead("nose_tip") - a.ahead("ear_top"))))
        found = []
        for sx in (-1, 1) if tip is not None else ():
            x = (np.arange(f.a.shape[1]) + .5 - e.zero) * sx
            c = f.a[int(tip[1] - .25 * e.unit):int(tip[1] + .45 * e.unit)][:, (x > .95 * e.unit) & (x < tip[0] - .1 * e.unit)].reshape(-1, 3)
            c = c[unlike(c, e.shades()) < SKIN + .05]
            if len(c) > .05 * e.unit ** 2:
                red = c[:, 0] / np.maximum(c[:, 1], 1)
                found.append(np.median(c[red >= np.percentile(red, 70)], 0))
        return max(found, key=lambda c: c.sum()) if found else None

    def belly(self):
        """Rows between which the belly is bare, or None."""
        m, f = self.m, self.see.f
        y0, y1 = self.f_row(m.row("armpit")), self.f_row(m.row("crotch"))
        x = np.abs(np.arange(f.on.shape[1]) + .5 + f.x0 - m.zero) < .55 * m.at("waist")[0]
        parts = [(a, b) for a, b in sheet.runs(self.skin[y0:y1, x].mean(1) > .6)]
        a, b = max(parts, key=lambda q: q[1] - q[0], default=(0, 0))
        return (f.y0 + y0 + a, f.y0 + y0 + b) if b - a > .15 * (y1 - y0) else None
