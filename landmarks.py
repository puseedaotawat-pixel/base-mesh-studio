"""Do the marks' drawn depths lie on the stage 2 skull? Lists marks and gaps in
pixels of the common frame. (Marks against each other: character.py.)

    python landmarks.py --character <id>
"""
import json

import numpy as np

import character
from skull import skull
from subject import FLOOR, MARKS, OUT, SCALE as S, SIDE_Z, front, side


def front_surface(shape, offset, row):
    """Side-view column of the skull's surface seen at a front-view position."""
    z = np.arange(shape.hi[2], 0, -0.25 * S)
    p = np.stack([np.full_like(z, offset * S), np.full_like(z, (FLOOR - row) * S), z], 1)
    inside = shape(p) < 0
    return z[inside.argmax()] / S + SIDE_Z if inside.any() else None


def main():
    values = json.loads((OUT / "skull.json").read_text())["parts"].values()
    shape = skull(np.array(list(values)))
    print("mark            offset    row   drawn depth  skull  difference")
    for spec in character.POINTS:
        key, m = spec["key"], MARKS.get(spec["key"], {})
        if spec["group"] != "head" or key.startswith("ear") or "side" not in m or len(m) < 2:
            continue
        x, y = front(key)
        z = front_surface(shape, x, y)
        if z:
            print(f"{key:14} {x:7.1f} {y:6.1f} {side(key)[0]:13.1f} {z:6.1f} {side(key)[0] - z:+11.1f}")


if __name__ == "__main__":
    main()
