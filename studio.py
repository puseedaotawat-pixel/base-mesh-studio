"""Base Mesh Studio: a bare low-poly character from pictures, as one program.

    python studio.py                a window of its own
    python studio.py --browser      only the server; open the printed address
    python studio.py --home <dir>   keep characters and results somewhere else

No network and no AI: the steps are the scripts of this folder (skull, head,
body, assemble, hair, clothes), each run as a process of its own. As a packed program
(build_studio.py) everything is kept in "BaseMeshStudio Data" beside the .exe.
"""
import argparse
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import threading
import time
import traceback
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = getattr(sys, "frozen", False)
TITLE = "Base Mesh Studio"


def run_step():
    """studio --step <script> <log> ...: the child process of one step."""
    name, log = sys.argv[2:4]
    sys.stdout = sys.stderr = open(log, "w", encoding="utf8", buffering=1)
    sys.argv = [name, *sys.argv[4:]]
    sys.path.insert(0, str(HERE))
    try:
        runpy.run_module(name, run_name="__main__", alter_sys=True)
    except Exception:           # for the log; left alone it would open a window of its own in the packed program
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__" and sys.argv[1:2] == ["--step"]:
    run_step()
    sys.exit(0)


def choose_home():
    if "--home" in sys.argv:
        return Path(sys.argv[sys.argv.index("--home") + 1]).resolve()
    if os.environ.get("SCULPT_HOME"):
        return Path(os.environ["SCULPT_HOME"])
    return Path(sys.executable).parent / "BaseMeshStudio Data" if FROZEN else HERE


HOME = choose_home()
os.environ["SCULPT_HOME"] = str(HOME)       # for character.py here and in every step
if HOME != HERE:
    HOME.mkdir(parents=True, exist_ok=True)
    for part in ("styles", "characters", "out"):    # samples, the first time only
        if not (HOME / part).exists() and (HERE / "samples" / part).exists():
            shutil.copytree(HERE / "samples" / part, HOME / part)
        elif not (HOME / part).exists() and part == "styles":
            shutil.copytree(HERE / part, HOME / part)
        (HOME / part).mkdir(exist_ok=True)
    # Styles, characters and hairstyles added to the program since then; nothing that is
    # there already is touched, and a sample that was removed does not come back
    for style in (HERE / "styles").glob("*.json"):
        if not (HOME / "styles" / style.name).exists():
            shutil.copy2(style, HOME / "styles")
    seen, samples = HOME / "samples.json", [f.name for f in (HERE / "samples" / "characters").glob("*")]
    known = json.loads(seen.read_text("utf8")) if seen.exists() else ["anime_woman", "chibi_girl"]
    for name in samples:
        if name not in known and not any((HOME / part / name).exists() for part in ("characters", "out")):
            for part in ("characters", "out"):
                shutil.copytree(HERE / "samples" / part / name, HOME / part / name)
    if set(samples) - set(known) or not seen.exists():
        seen.write_text(json.dumps(sorted({*known, *samples})), "utf8")
    for style in (f for kind in ("hair", "wear") for f in (HERE / "samples" / "characters").glob(f"*/{kind}/*/")):
        kept = HOME / style.relative_to(HERE / "samples")
        if kept.parents[1].is_dir() and not kept.exists():      # the character is still there
            shutil.copytree(style, kept)

import character  # noqa: E402  (needs SCULPT_HOME)
import mark  # noqa: E402
from mark import ID, Refused, write_json  # noqa: E402

UI = HERE / "studio"
EXPORT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}(\.lowpoly\.json|\.glb|\.obj|\.mtl|\.png)")
mark.KINDS[".json"] = "application/json; charset=utf-8"
HEAD_SOURCES = ("skull", "head", "sdf", "outline", "mesher", "subject", "checks")
MAKERS = {"marks.json": "hair", "cage.txt": "facet_hair", "character.json": "hair_trace"}   # the step for a hairstyle's file
TRACED = "picture"      # the hairstyle that is made from the character's own pictures
WORN = "clothes"        # the outfit that is made from them (wear_trace.py)
NOTHING = 3             # hair_trace.py, wear_trace.py: they show no hair, or nothing worn


def read_json(path, default=None):
    return json.loads(path.read_text("utf8")) if path.exists() else default


# ------------------------------------------------------------------ building

def pixels(source):
    """A picture, a file or its bytes, as an array: rows from the top, RGB."""
    import numpy as np
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QImage, QImageReader
    kept = QByteArray(source if isinstance(source, bytes) else source.read_bytes())
    device = QBuffer(kept)
    device.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(device)
    reader.setAutoTransform(True)           # as browsers show it
    reader.setAllocationLimit(1024)
    image = reader.read()
    if image.isNull():
        raise RuntimeError(f"{getattr(source, 'name', 'picture')}: {reader.errorString()}")
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    a = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
    return a[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy()


def decode(source, target):
    """A picture to a numpy file."""
    import numpy as np
    np.save(target, pixels(source))


def read(pictures, style):
    """The style, the views and the points of a figure that has its hair and clothes on (sheet.py),
    from its front and side picture (None: both are in the first). For a bare one only where
    the views stand; "unread" is why there are no points."""
    import sheet
    if style != "auto" and not (character.STYLES / f"{style}.json").exists():
        raise Refused("ไม่พบสไตล์นี้")
    try:
        found = sheet.read(*[pixels(b) if b else None for b in pictures], sheet.based(), None if style == "auto" else style)
        if "points" not in found:
            return found
        bad = [q for q in character.check({"height": 1.6, **found}) if q["level"] in ("missing", "error")]
    except sheet.Unread as why:
        return {"unread": str(why), "bodiless": isinstance(why, sheet.Bodiless)}
    except Exception:           # a kind of picture nobody thought of: its outline can still be used
        traceback.print_exc()
        return {"unread": "รูปแบบนี้โปรแกรมยังอ่านไม่ออก: ใช้รูปตัวละครเต็มตัว ด้านหน้าและด้านข้าง บนพื้นสีเรียบ"}
    return {"unread": bad[0]["text"], "views": found["views"]} if bad else found


def hairstyles(folder):
    """{name: its file}: lines marked on the picture (hair.py), or facets laid by hand (facet_hair.py). A character
    whose pictures show it with its hair on has them for one more (hair_trace.py), unless they turned out to show none."""
    found = {f.parent.name: f for kind in ("marks.json", "cage.txt") for f in sorted(folder.glob(f"hair/*/{kind}"))}
    return {TRACED: folder / "character.json", **found} if shown(folder, "hair.json") else found


def shown(folder, report):
    """The character's pictures show it with hair and clothes on, and no step has found since (its report) that they do not."""
    file, seen = folder / "character.json", HOME / "out" / folder.name / report
    return bool(read_json(file, {}).get("dressed")) and not (
        read_json(seen, {}).get("none") and seen.stat().st_mtime >= file.stat().st_mtime)


def outfits(folder):
    """{name: (its file, the hairstyle under it)}: clothes laid by hand (facet_wear.py), and those of the character's
    own pictures (wear_trace.py)."""
    found = {}
    for f in sorted(folder.glob("wear/*/cage.txt")):
        words = [line.split() for line in f.read_text("utf8").splitlines() if line.startswith("hair ")]
        found[f.parent.name] = f, words[0][1] if words else ""
    if WORN not in found and shown(folder, "wear.json"):
        found[WORN] = folder / "character.json", TRACED if TRACED in hairstyles(folder) else ""
    return found


class Stopped(Exception):
    pass


class Job:
    """One character being built. The steps' results stay in out/<id>/."""
    def __init__(self, name, hair, hair_only=False):
        self.name, self.hair, self.hair_only = name, hair, hair_only
        self.out = HOME / "out" / name
        self.state, self.step, self.error, self.detail, self.warnings, self.bald, self.bare_only = "running", "", "", "", [], False, False
        self.begun, self.ended, self.children, self.stopping = time.time(), None, [], False
        self.facet = character.build(character.load(name)) == "facet"
        bare = ["picture", "facet"] if self.facet else ["picture", "skull", "head", "body", "assemble"]
        styles, clothes = hairstyles(character.CHARACTERS / name), outfits(character.CHARACTERS / name)
        style = clothes[hair][1] if hair in clothes else hair
        self.dress = []         # (step, its option, what is put on): the hair, then the clothes over it
        if style:
            self.dress.append((MAKERS[styles[style].name], "--style", style))
        if hair in clothes:
            self.dress.append(("wear_trace" if clothes[hair][0].name == "character.json" else "facet_wear", "--outfit", hair))
        self.steps = ([] if hair_only else bare) + [step for step, *_ in self.dress]
        self.done = []
        threading.Thread(target=self.work, daemon=True).start()

    def about(self):
        return {"id": self.name, "state": self.state, "step": self.step, "steps": self.steps, "done": self.done,
                "error": self.error, "detail": self.detail, "warnings": self.warnings, "bald": self.bald, "bare": self.bare_only,
                "seconds": round((self.ended or time.time()) - self.begun, 1)}

    def start(self, step, *more):
        log = self.out / f"log_{step}.txt"
        me = [sys.executable] if FROZEN else [sys.executable, str(HERE / "studio.py")]
        if self.stopping:
            raise Stopped
        child = subprocess.Popen([*me, "--step", step, str(log), "--character", self.name, *more], cwd=HERE,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},    # small matrices only
                                 # Below the window's own priority, so that it stays smooth
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                 | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        self.children.append(child)
        return step, child, log, time.time()

    def finish(self, started, result):
        step, child, log, since = started
        code = child.wait()
        if self.stopping:
            raise Stopped
        if step == "hair_trace" and code == NOTHING:
            self.bald = True
            return self.done.append(step)
        if step == "wear_trace" and code == NOTHING:
            self.bare_only = True
            return self.done.append(step)
        path = self.out / result
        # A step also ends with an error code when its result is usable but not flawless
        if not path.exists() or path.stat().st_mtime < since - 2:
            text = log.read_text("utf8", "replace").strip() if log.exists() else ""
            self.step, self.detail = step, text[-1500:]
            raise RuntimeError(text.splitlines()[-1] if text else f"exit code {code}")
        if code:
            self.warnings.append(step)
        self.done.append(step)

    def head_key(self):
        """Changes whenever the head has to be sculpted again."""
        folder, data = character.CHARACTERS / self.name, character.load(self.name)
        body = {p["key"] for p in character.POINTS if p["group"] == "body"} - {"crown", "sole", "neck"}
        data["points"] = {k: v for k, v in data["points"].items() if k not in body}
        h = hashlib.sha256(json.dumps([data["points"], data["views"], data["height"]], sort_keys=True).encode())
        files = [folder / "head.json", *(folder / data["views"][v]["image"] for v in ("front", "side"))]
        for f in [*files, *(HERE / f"{s}.py" for s in HEAD_SOURCES)]:
            h.update(f.read_bytes() if f.exists() else b"-")
        return h.hexdigest()

    def work(self):
        try:
            if not self.hair_only:
                self.bare()
            for step, option, what in self.dress:
                self.step = step
                self.finish(self.start(step, option, what), f"{self.name}_{what}.lowpoly.json")
            (self.out / "thumb.png").unlink(missing_ok=True)
            self.state, self.step = "done", ""
        except Stopped:
            self.state = "stopped"
        except Exception as e:  # shown to the user, whatever it was
            self.state, self.error = "failed", f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e)
        finally:
            for c in self.children:
                if c.poll() is None:
                    c.kill()
            self.ended = time.time()

    def bare(self):
        """The bare body, from its pictures and points."""
        self.out.mkdir(parents=True, exist_ok=True)
        self.step = "picture"
        for view, file in character.pictured(character.load(self.name)).items():
            decode(character.CHARACTERS / self.name / file, self.out / f"{view}.npy")
        self.done.append("picture")
        if self.facet:
            self.step = "facet"
            return self.finish(self.start("facet"), f"{self.name}.lowpoly.json")
        key, kept = self.head_key(), self.out / "head.key"
        body = self.start("body")           # needs only the picture: beside the head
        if not (kept.exists() and kept.read_text() == key and (self.out / "head_overlay.npz").exists()):
            kept.unlink(missing_ok=True)
            self.step = "skull"
            self.finish(self.start("skull"), "skull.json")
            self.step = "head"
            self.finish(self.start("head"), "head_overlay.npz")
            kept.write_text(key)
        else:
            self.done += ["skull", "head"]
        self.step = "body"
        self.finish(body, "body.json")
        self.step = "assemble"
        self.finish(self.start("assemble"), f"{self.name}.lowpoly.json")

    def stop(self):
        self.stopping = True
        for c in self.children:
            if c.poll() is None:
                c.kill()


JOB, LOCK = None, threading.Lock()


# ------------------------------------------------------------------ the server

def models(name):
    """What has been built: "" is the bare body, else the name of the hair or the outfit."""
    out, folder = HOME / "out" / name, character.CHARACTERS / name
    styles = {*hairstyles(folder), *outfits(folder)}
    return sorted(f.name[len(name):-len(".lowpoly.json")].lstrip("_") for f in out.glob(f"{name}*.lowpoly.json")
                  if f.name == f"{name}.lowpoly.json" or f.name[len(name)] == "_"
                  and f.name[len(name) + 1:-len(".lowpoly.json")] in styles)


def bare_is_current(folder):
    """Nothing the bare body is made from has changed since it was built."""
    model = HOME / "out" / folder.name / f"{folder.name}.lowpoly.json"
    made_from = [f for f in folder.iterdir() if f.is_file()]
    made = character.build(character.load(folder.name)) == "facet" or (model.parent / "skull.obj").exists()
    return model.exists() and made and all(f.stat().st_mtime <= model.stat().st_mtime for f in made_from)


def about(folder):
    name, out = folder.name, HOME / "out" / folder.name
    file, model = folder / "character.json", out / f"{folder.name}.lowpoly.json"
    styles, clothes = hairstyles(folder), outfits(folder)
    data, made = read_json(file), {h: f.stat().st_mtime for h, f in [*styles.items(), *((w, f) for w, (f, _) in clothes.items())]}
    dressed = {h: out / f"{name}_{h}.lowpoly.json" for h in made}
    return {"id": name, "data": data, "models": models(name), "report": read_json(out / "report.json") if model.exists() else None,
            "thumb": (out / "thumb.png").stat().st_mtime if (out / "thumb.png").exists() else None,
            "built": model.stat().st_mtime if model.exists() else None, "changed": file.stat().st_mtime,
            "hair": list(styles), "laid": [h for h, f in styles.items() if f.name == "cage.txt"],
            "traced": [h for h, f in styles.items() if f.name == "character.json"], "overlap": read_json(out / "hair.json", {}).get("overlap"),
            "outfits": {w: h for w, (_, h) in clothes.items()}, "worn": [w for w, (f, _) in clothes.items() if f.name == "character.json"],
            "covered": read_json(out / "wear.json", {}).get("overlap"),
            "stale": [h for h, f in dressed.items() if f.exists() and f.stat().st_mtime < made[h]],
            "body": read_json(folder / "body.json", {})}


def named(file):
    """A style of the user's folder; one that came with the program goes by the name it has there now."""
    style, own = read_json(file), HERE / "styles" / file.name
    return {**style, **({"title": read_json(own)["title"]} if own.exists() else {}), "bodied": bool(character.base(file.stem, style))}


class Handler(mark.Handler):
    def get(self, path):
        if path == [""]:
            self.file(UI, "index.html")
        elif path[0] in ("ui", "vendor", "mark") and len(path) == 2:
            self.file({"ui": UI, "vendor": UI / "vendor", "mark": mark.WEB}[path[0]], path[1])
        elif path == ["api", "studio"]:
            self.send(200, {"characters": [about(f.parent) for f in sorted(character.CHARACTERS.glob("*/character.json"))],
                            "styles": {f.stem: named(f) for f in sorted(character.STYLES.glob("*.json"))},
                            "points": character.POINTS, "job": JOB and JOB.about(), "home": str(HOME)})
        elif path == ["api", "job"]:
            self.send(200, JOB.about() if JOB else {"state": "none"})
        elif path[:2] == ["api", "model"] and len(path) in (3, 4):
            folder, hair = self.folder(path[2]), path[3] if len(path) == 4 else ""
            if hair and not ID.fullmatch(hair):
                raise FileNotFoundError
            self.file(HOME / "out" / folder.name, folder.name + (f"_{hair}" if hair else "") + ".lowpoly.json")
        elif path[0] == "thumb" and len(path) == 2:
            self.file(HOME / "out" / self.folder(path[1]).name, "thumb.png")
        else:
            super().get(path)

    def post(self, path):
        global JOB
        if path[0] != "api" or len(path) < 2 or path[1] in ("image", "check", "character", "style", "hair"):
            return super().post(path)
        if self.headers.get("X-Sculpt") != "1":
            raise Refused("missing header")
        size = int(self.headers.get("Content-Length", 0))
        if size > mark.LIMIT * (2 if path[1] == "read" else 1):
            raise Refused("ไฟล์ใหญ่เกิน 40 MB")
        body = self.rfile.read(size)
        if path[1] == "stop":
            if JOB:
                JOB.stop()
            return self.send(200, {"ok": True})
        if path[1] == "read" and len(path) == 4 and path[3].isdigit():
            # read/<style, or auto>/<size of the front picture>: that picture, then the side one if it is another
            both = body[:int(path[3])], body[int(path[3]):]
            for picture in filter(None, both):
                mark.image_kind(picture)
            return self.send(200, read(both, path[2]))
        folder = self.folder(path[2]) if len(path) > 2 else None
        if folder is None or not (folder / "character.json").exists():
            raise FileNotFoundError
        name = folder.name
        if path[1] == "build":
            wanted = json.loads(body or b"{}")
            hair = wanted.get("hair") or ""
            if hair and not (isinstance(hair, str) and ID.fullmatch(hair) and (hair in hairstyles(folder) or hair in outfits(folder))):
                raise Refused("ไม่พบทรงผมหรือชุดนี้")
            bad = [q for q in character.check(character.load(name)) if q["level"] in ("missing", "error")]
            if bad:
                raise Refused(f"จุดยังไม่พร้อม {len(bad)} ข้อ: {bad[0]['text']}")
            data, style = character.load(name), character.STYLES / f"{character.load(name).get('style')}.json"
            if data.get("dressed") and not (style.exists() and character.base(style.stem, read_json(style))):
                raise Refused("สไตล์ของตัวละครนี้ยังไม่มี Base Mesh ในโปรแกรมนี้: เลือก Style แบบ Low-poly แล้วกด Generate Again")
            with LOCK:
                if JOB and JOB.state == "running":
                    raise Refused("กำลังสร้างตัวอื่นอยู่")
                JOB = Job(name, hair, bool(hair and wanted.get("hairOnly") and bare_is_current(folder)))
            self.send(200, JOB.about())
        elif path[1] == "settings":
            wanted, kept = json.loads(body), read_json(folder / "body.json", {})
            for key in ("hand_width", "rings"):
                if key not in wanted:
                    continue
                if wanted[key] is None:
                    kept.pop(key, None)
                elif key == "hand_width":
                    kept[key] = min(1.0, max(0.3, float(wanted[key])))
                else:
                    kept[key] = {k: min(16, max(2, int(wanted[key][k]))) for k in ("torso", "leg", "arm")}
            write_json(folder / "body.json", kept)
            self.send(200, kept)
        elif path[1] == "thumb":
            if mark.image_kind(body) != ".png":
                raise Refused("PNG only")
            (HOME / "out" / name / "thumb.png").write_bytes(body)
            self.send(200, {"ok": True})
        elif path[1] == "export" and len(path) == 4:
            if not EXPORT.fullmatch(path[3]):
                raise Refused("ชื่อไฟล์ไม่ถูกต้อง")
            target = HOME / "exports" / name
            target.mkdir(parents=True, exist_ok=True)
            file = target / path[3]
            if file.exists() and file.read_bytes() != body:     # it may have been edited since
                older = target / "older" / time.strftime("%Y%m%d-%H%M%S", time.localtime(file.stat().st_mtime))
                older.mkdir(parents=True, exist_ok=True)
                file.replace(older / file.name)
            file.write_bytes(body)
            self.send(200, {"file": str(file)})
        elif path[1] == "reveal":
            target = HOME / "exports" / name
            if target.is_dir():
                os.startfile(target)
            self.send(200, {"ok": target.is_dir()})
        elif path[1] == "remove":
            if JOB and JOB.state == "running" and JOB.name == name:
                raise Refused("กำลังสร้างตัวนี้อยู่")
            # Into the trash folder, never gone for good
            bin_ = HOME / "trash" / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
            bin_.mkdir(parents=True)
            shutil.move(folder, bin_ / "character")
            if (HOME / "out" / name).exists():
                shutil.move(HOME / "out" / name, bin_ / "out")
            self.send(200, {"trash": str(bin_)})
        else:
            raise FileNotFoundError


# ------------------------------------------------------------------ the window

def window(address, shot=None):
    from PySide6.QtCore import Qt, QTimer, QUrl
    from PySide6.QtGui import QColor, QIcon
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication, QMainWindow
    if FROZEN:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("BaseMeshStudio")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    main, view = QMainWindow(), QWebEngineView()
    main.setWindowTitle(TITLE)
    main.setWindowIcon(QIcon(str(UI / "icon.png")))
    view.page().setBackgroundColor(QColor("#0b0c0e"))
    view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
    view.load(QUrl(address))
    main.setCentralWidget(view)
    main.resize(1440, 880)
    main.show()
    if shot:                # for checking the packed program: a picture of the window, then quit
        QTimer.singleShot(12000, lambda: (view.grab().save(shot), app.quit()))
    app.exec()


def main():
    args = argparse.ArgumentParser(description=TITLE)
    args.add_argument("--browser", action="store_true")
    args.add_argument("--home")
    args.add_argument("--port", type=int, default=0)
    args.add_argument("--shot", help=argparse.SUPPRESS)
    args = args.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port or (5194 if args.browser else 0)), Handler)
    server.daemon_threads = True
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    try:
        if args.browser:
            print(address, flush=True)
            server.serve_forever()
        else:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            window(address, args.shot)
    except KeyboardInterrupt:
        pass
    finally:
        if JOB:
            JOB.stop()


if __name__ == "__main__":
    main()
