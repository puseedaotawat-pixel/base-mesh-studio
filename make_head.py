"""Build a character's low-poly head from its picture and marks, start to finish.

    python make_head.py <id> [--pictures]

Results land in out/<id>/. --pictures also renders the head and the low-poly
head for looking at (about a minute more).
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
BLENDER = os.environ.get("BLENDER", "C:/Program Files/Blender Foundation/Blender 5.1/blender.exe")


def run(*command, quiet=False):
    r = subprocess.run([str(c) for c in command], cwd=HERE, text=True, encoding="utf8",
                       errors="replace", stdout=subprocess.PIPE if quiet else None,
                       stderr=subprocess.STDOUT if quiet else None)
    if r.returncode:
        sys.exit(f"{r.stdout or ''}\nfailed: {' '.join(map(str, command[:4]))} ...")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    name = sys.argv[1]
    os.environ["PYTHONIOENCODING"] = "utf8"
    import character
    views, out = character.load(name)["views"], HERE / "out" / name
    out.mkdir(parents=True, exist_ok=True)
    blender = [BLENDER, "-b", "--factory-startup", "--python-exit-code", 1, "-P"]
    for view in ("front", "side"):
        source, target = character.CHARACTERS / name / views[view]["image"], out / f"{view}.npy"
        if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
            run(*blender, "read_image.py", "--", source, target, quiet=True)
    for step in ("skull", "head", "template", "refine"):
        print(f"\n===== {step} =====", flush=True)
        run(sys.executable, f"{step}.py", "--character", name)
    if "--pictures" in sys.argv:
        jobs = [subprocess.Popen([*map(str, blender), "render_skull.py", "--", what, "--character", name],
                                 cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                for what in ("head", "refined")]
        if any([j.wait() for j in jobs]):
            sys.exit("rendering failed")
        print(f"\npictures: {out / 'head.png'}, {out / 'refined.png'}")


if __name__ == "__main__":
    main()
