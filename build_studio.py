"""Pack Base Mesh Studio as a program that needs no Python.

    python build_studio.py      ->  dist/BaseMeshStudio/BaseMeshStudio.exe

Needs PyInstaller and PySide6. The whole folder is the program: copy it as one.
Characters made with a packed program ("BaseMeshStudio Data") are kept. If the
program is open, the new one waits in dist/BaseMeshStudio.new: close the program,
then  python build_studio.py --swap
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST, NAME = HERE / "dist", "BaseMeshStudio"
SAMPLES = ("anime_woman", "chibi_girl", "adventurer_boy")
STEPS = ("skull", "head", "body", "assemble", "facet", "hair", "facet_hair", "hair_trace", "facet_wear", "wear_trace")


def swap():
    """Put the new program in the place of the old one. The folder itself and the
    characters in it stay where they are: an open Explorer window may hold them."""
    program, new, old = DIST / NAME, DIST / f"{NAME}.new", DIST / f"{NAME}.old"
    parts = ("_internal", f"{NAME}.exe")        # the first cannot be moved while the program is open
    program.mkdir(exist_ok=True)
    shutil.rmtree(old, ignore_errors=True)
    old.mkdir(exist_ok=True)
    try:
        for part in parts:
            if (program / part).exists():
                (program / part).rename(old / part)
    except OSError:
        for part in parts:
            if (old / part).exists():
                (old / part).rename(program / part)
        old.rmdir()
        sys.exit(f"{NAME} is open: close it, then run  python build_studio.py --swap")
    for part in parts:
        (new / part).rename(program / part)
    shutil.rmtree(old, ignore_errors=True)
    shutil.rmtree(new, ignore_errors=True)
    size = sum(f.stat().st_size for part in parts for f in (program / part, *(program / part).rglob("*")) if f.is_file())
    print(f"{program / (NAME + '.exe')}  {size / 1e6:.0f} MB")


def main():
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work / "samples" / "characters").mkdir(parents=True)
        for name in SAMPLES:
            if not (HERE / "characters" / name).is_dir():       # the published source has none
                continue
            shutil.copytree(HERE / "characters" / name, work / "samples" / "characters" / name)
            built = [f for f in (HERE / "out" / name).glob("*")
                     if f.name.endswith(".lowpoly.json") or f.name in ("report.json", "thumb.png")]
            (work / "samples" / "out" / name).mkdir(parents=True)
            for f in built:
                shutil.copy2(f, work / "samples" / "out" / name)
        command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--log-level", "WARN",
                   "--name", NAME, "--icon", HERE / "studio" / "icon.ico", "--distpath", work / "dist",
                   "--workpath", work / "build", "--specpath", work, "--exclude-module", "tkinter",
                   "--add-data", f"{HERE / 'studio'};studio", "--add-data", f"{HERE / 'web'};web",
                   "--add-data", f"{HERE / 'styles'};styles", "--add-data", f"{HERE / 'points.json'};.",
                   "--add-data", f"{HERE / 'cage.json'};.", "--add-data", f"{HERE / 'cage_woman.txt'};.",
                   "--add-data", f"{work / 'samples'};samples"]
        for part, place in (("mesh_*.json", "."), ("ready/*.json", "ready"),    # finished bodies, hair and clothes, if there are any
                            ("LICENSE", "licenses"), ("licenses/*", "licenses")):
            if any(HERE.glob(part)):
                command += ["--add-data", f"{HERE / part};{place}"]
        for step in STEPS:
            command += ["--hidden-import", step]
        subprocess.run([*map(str, command), str(HERE / "studio.py")], check=True, cwd=HERE)
        qt = work / "dist" / NAME / "_internal" / "PySide6"     # what the program never shows
        for f in [*(qt / "resources").glob("*.debug.*"), qt / "resources" / "qtwebengine_devtools_resources.pak",
                  *(f for f in (qt / "translations").rglob("*") if f.is_file() and f.name != "en-US.pak")]:
            f.unlink(missing_ok=True)
        DIST.mkdir(exist_ok=True)
        shutil.rmtree(DIST / f"{NAME}.new", ignore_errors=True)
        shutil.move(work / "dist" / NAME, DIST / f"{NAME}.new")
    swap()


if __name__ == "__main__":
    swap() if "--swap" in sys.argv else main()
