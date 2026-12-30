"""Character settings: one folder per character, characters/<id>/character.json.

    python character.py            check every character
    python character.py <id>       check one, and list its points in metres

All positions in the file are pixels of the character's own picture. `to_metres`
turns them into the model's space: Y up, facing +Z, soles at y = 0.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
# Where characters, styles and results are kept: here, or the program's own folder (studio.py)
HOME = Path(os.environ.get("SCULPT_HOME") or HERE)
CHARACTERS = HOME / "characters"
STYLES = HOME / "styles"
POINTS = json.loads((HERE / "points.json").read_text("utf8"))["points"]
SLOTS = {"pair": ("left", "right"), "middle": ("middle",)}

# Tolerances as a share of the figure's height
PAIR, LEVEL = 0.004, 0.005
SCALE = 0.02      # largest difference in size between the two views
# From top to bottom, in the front view
ORDER = ["crown", "eye_top", "iris", "eye_bottom", "nose_base", "mouth_middle",
         "chin", "neck", "shoulder", "armpit", "chest", "waist", "hip", "knee", "ankle", "sole"]


def slots(spec):
    """Every place a point can have: (view, slot)."""
    return ([("front", s) for s in SLOTS.get(spec.get("front"), ())]
            + ([("side", "side")] if spec.get("side") else []))


def load(name):
    return json.loads((CHARACTERS / name / "character.json").read_text("utf8"))


def base(key, style):
    """Whose body facet.py moves for a style: its own, the one it was saved from, or None."""
    return style.get("body") or (key if style.get("build") == "facet" or (HERE / f"mesh_{key}.json").exists() else None)


def build(c):
    """How the character is made: "facet", its style's body is moved onto its marks (facet.py), or None,
    head and body are sculpted from its outline, which only a bare figure shows."""
    file = STYLES / f"{c.get('style')}.json"
    return "facet" if c.get("dressed") else json.loads(file.read_text("utf8")).get("build") if file.exists() else None


def span(c, view):
    """Rows of the crown and the soles in a view."""
    slot = "middle" if view == "front" else "side"
    p = c["points"]
    try:
        return p["crown"][slot][1], p["sole"][slot][1]
    except KeyError:
        return None


def scale(c, view):
    crown, sole = span(c, view)
    return c["height"] / (sole - crown)


def to_metres(c, view, xy):
    """Pixels -> (horizontal, height): x in the front view, z in the side view.
    +x is the picture's right, +z is where the face looks."""
    v, s = c["views"][view], scale(c, view)
    return (xy[0] - v["zero"]) * s * v.get("facing", 1), (span(c, view)[1] - xy[1]) * s


def pictured(c):
    """The pictures of a character: {view: file}. A sheet is both its front and its side; a back view is named only
    if it is a picture of its own."""
    files = {view: v.get("image") for view, v in c["views"].items()}
    return {view: file for view, file in files.items() if view != "back" or file not in (None, files["front"])}


def check(c):
    """Problems a person should look at: dicts of level, key and Thai text."""
    out = []
    add = lambda level, key, text: out.append({"level": level, "key": key, "text": text})
    pts = c["points"]
    names = {s["key"]: s["name"] for s in POINTS}
    for s in POINTS:
        gone = [slot for _, slot in slots(s) if slot not in pts.get(s["key"], {})]
        if gone:
            where = {"left": "หน้า-ซ้าย", "right": "หน้า-ขวา", "middle": "หน้า", "side": "ข้าง"}
            add("missing", s["key"], f"{s['name']}: ยังไม่ได้มาร์ก ({', '.join(where[g] for g in gone)})")
    ok = {}
    for view in ("front", "side"):
        r = span(c, view)
        ok[view] = bool(r) and r[1] - r[0] > 10
        if r and not ok[view]:
            add("error", "sole", "ฝ่าเท้าต้องอยู่ต่ำกว่ายอดหัว")
    if not ok["front"]:
        return out
    crown, sole = span(c, "front")
    tall, zero = sole - crown, c["views"]["front"]["zero"]
    for s in POINTS:
        p = pts.get(s["key"], {})
        if "left" in p and "right" in p:
            l, r = p["left"], p["right"]
            if l[0] >= zero or r[0] <= zero:
                add("error", s["key"], f"{s['name']}: จุดซ้ายกับขวาต้องอยู่คนละฝั่งของเส้นกลาง")
                continue
            dx, dy = abs((zero - l[0]) - (r[0] - zero)), abs(l[1] - r[1])
            if max(dx, dy) > PAIR * tall:
                add("warn", s["key"], f"{s['name']}: ซ้ายกับขวาต่างกัน {max(dx, dy):.1f} px")
        f = p.get("middle") or p.get("left")
        if ok["side"] and f and "side" in p and s.get("level", True):
            a, b = (to_metres(c, "front", f)[1], to_metres(c, "side", p["side"])[1])
            if abs(a - b) > LEVEL * c["height"]:
                add("warn", s["key"], f"{s['name']}: ภาพข้าง{'สูง' if b > a else 'ต่ำ'}กว่าภาพหน้า "
                                      f"{abs(a - b) / scale(c, 'front'):.1f} px")
    if ok["side"]:
        ratio = scale(c, "front") / scale(c, "side")
        if abs(ratio - 1) > SCALE:
            add("warn", "crown", f"ตัวในสองภาพสูงไม่เท่ากัน {abs(ratio - 1) * 100:.1f}% (ปรับสเกลให้แล้ว)")
    rows = [(k, (pts[k].get("middle") or pts[k].get("left"))) for k in ORDER if k in pts]
    rows = [(k, p[1]) for k, p in rows if p]
    at, pairs = dict(rows), [*zip(rows, rows[1:])]
    if brow := pts.get("brow_inner", {}).get("left"):       # of a frown it is lower than the top of the eye
        brow = "brow_inner", brow[1]
        pairs += [((k, at[k]), brow) for k in ("crown",) if k in at] + [(brow, (k, at[k])) for k in ("iris",) if k in at]
    for (a, ya), (b, yb) in pairs:
        if yb <= ya:
            add("error", b, f"{names[b]} ต้องอยู่ต่ำกว่า{names[a]}")
    return out


def proportions(c):
    """Numbers that tell styles apart, as shares of the height or of the head."""
    p, tall = c["points"], None
    at = lambda k: (p.get(k, {}).get("middle") or p.get(k, {}).get("left"))
    if not (span(c, "front") and at("chin")):
        return {}
    crown, sole = span(c, "front")
    head, tall = at("chin")[1] - crown, sole - crown
    width = lambda k: p[k]["right"][0] - p[k]["left"][0]
    out = {"heads_tall": tall / head}
    for name, key in (("ear_to_ear", "ear_outer"), ("eye_spacing", "iris"), ("mouth_width", "mouth_corner")):
        if {"left", "right"} <= p.get(key, {}).keys():
            out[name + "_per_head"] = width(key) / head
    if at("iris"):
        out["eye_level_in_head"] = (at("iris")[1] - crown) / head
    if at("eye_top") and at("eye_bottom"):
        out["eye_height_per_head"] = (at("eye_bottom")[1] - at("eye_top")[1]) / head
    for name, key in (("shoulder_width", "shoulder"), ("waist_width", "waist"), ("hip_width", "hip"),
                      ("arm_span", "fingertip")):
        if {"left", "right"} <= p.get(key, {}).keys():
            out[name + "_per_height"] = width(key) / tall
    if at("crotch"):
        out["leg_per_height"] = (sole - at("crotch")[1]) / tall
    return {k: round(v, 3) for k, v in out.items()}


def main():
    names = sys.argv[1:] or sorted(f.parent.name for f in CHARACTERS.glob("*/character.json"))
    for name in names:
        c = load(name)
        total = sum(len(slots(s)) for s in POINTS)
        done = sum(slot in c["points"].get(s["key"], {}) for s in POINTS for _, slot in slots(s))
        print(f"{name}: {done}/{total} marks, {c['height']} m, style {c.get('style')}")
        for q in check(c):
            print(f"  {q['level']:7} {q['text']}")
        print("  " + "  ".join(f"{k} {v}" for k, v in proportions(c).items()))
        if len(sys.argv) > 1:
            for s in POINTS:
                for view, slot in slots(s):
                    if slot in c["points"].get(s["key"], {}):
                        h, y = to_metres(c, view, c["points"][s["key"]][slot])
                        print(f"  {s['id']:2} {s['key']:13}{slot:7} {'x' if view == 'front' else 'z'} {h:+.4f}  y {y:.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
