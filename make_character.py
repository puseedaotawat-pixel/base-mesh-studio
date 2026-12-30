"""Build a whole bare character from its picture and marks, in one command.

    python make_character.py <id> [--keep-head]

picture -> head (make_head.py) -> body (body.py) -> one skin, joints and face
(assemble.py) -> pictures (render_views.py). Results in out/<id>/:
<id>.lowpoly.json for LowPoly Studio, views.png to draw hair and clothes over.
--keep-head uses the head made last time (about a minute less).
A character in a faceted style ("build": "facet") is one step: facet.py.
"""
import subprocess
import sys

import character
from make_head import BLENDER, HERE, run


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("-")]
    if len(names) != 1:
        sys.exit(__doc__)
    name = names[0]
    problems = [q for q in character.check(character.load(name)) if q["level"] in ("missing", "error")]
    if problems:
        sys.exit("marks to fix first (python mark.py):\n" + "\n".join("  " + q["text"] for q in problems))
    faceted = character.build(character.load(name)) == "facet"
    if faceted:
        import studio
        data, out = character.load(name), character.HOME / "out" / name
        out.mkdir(parents=True, exist_ok=True)
        for view, file in character.pictured(data).items():
            studio.decode(character.CHARACTERS / name / file, out / f"{view}.npy")
    elif "--keep-head" not in sys.argv:
        run(sys.executable, "make_head.py", name)
    for step in ("facet",) if faceted else ("body", "assemble"):
        print(f"\n===== {step} =====", flush=True)
        run(sys.executable, f"{step}.py", "--character", name)
    jobs = [subprocess.Popen([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P", f"{script}.py",
                              "--", "--character", name], cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for script in (("render_views",) if faceted else ("render_body", "render_views"))]
    if any([j.wait() for j in jobs]):
        sys.exit("rendering failed")
    out = HERE / "out" / name
    print(f"\nLowPoly Studio file: {out / (name + '.lowpoly.json')}")
    print(f"pictures: {out / 'views.png'} (draw over this), {out / 'turn.png'}" + ("" if faceted else f", {out / 'body.png'}"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
